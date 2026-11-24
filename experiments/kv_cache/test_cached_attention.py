"""Reference/import/generation checks; simulators run only with explicit flags."""
import argparse
import time
from pathlib import Path
import numpy as np
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.cached_attention import make_cached_attention_model
from .reference import CachedAttention, quantize_relative_bias, window_reference

ITERS = 10

def stimulus(workload="performance"):
    rng = np.random.default_rng(731)
    bias = quantize_relative_bias(rng.normal(0, .3, (16,3)))
    # Two interleaved groups, repeated eviction, then reuse only group zero.
    schedule = ([(0,1)]+[(0,0)]*(ITERS-1) if workload=="performance" else
                [(0,1),(1,1),(0,0),(1,0),(0,0),(1,0),(0,0),(0,1),(1,0),(0,0)])
    assert len(schedule)==ITERS
    qkv = rng.integers(-48,49,(len(schedule),4,3072),dtype=np.int8)
    control = np.array([[command]*4 for command in schedule],dtype=np.int32)
    engine = CachedAttention(bias,groups=2)
    expected=[]
    history={}
    for row, (group,reset) in zip(qkv,schedule):
        if reset:
            engine.reset(group)
            history[group]=[]
        history[group].append(row.copy())
        result=engine.step(row,group=group)
        oracle=window_reference(np.stack(history[group],axis=1),bias)[-1]
        np.testing.assert_array_equal(result.values,oracle.values)
        expected.append(result.values)
    return bias, {'qkv_q':qkv,'control':control}, np.stack(expected)


def validate_controls(control):
    if control.dtype!=np.int32 or control.ndim!=3 or control.shape[1:]!=(4,2):
        raise ValueError('control must be INT32 [iterations,4,2]')
    active=set()
    for frame in control:
        if not np.all(frame==frame[0]):
            raise ValueError('all four lanes must use the same group/reset')
        group,reset=map(int,frame[0])
        if group not in (0,1) or reset not in (0,1):
            raise ValueError('invalid group/reset')
        if reset: active.add(group)
        if group not in active: raise ValueError('reset required before first use')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--x86',action='store_true')
    parser.add_argument('--aie',action='store_true')
    parser.add_argument('--workload',choices=('performance','regression'),default='performance')
    parser.add_argument('--fused',action='store_true',help='Use the original scalar baseline')
    parser.add_argument('--no-profile',action='store_true')
    parser.add_argument('--trace',action='store_true',help='Collect diagnostic events; slower')
    args=parser.parse_args()
    bias,feeds,expected=stimulus(args.workload)
    validate_controls(feeds['control'])
    model=from_onnx(make_cached_attention_model(bias,modular=not args.fused),
        {'Part':'xilinx_vek280_base','AIEConfig':{'Iterations':ITERS,'MaxTiles':16,'Optimize':'throughput'},
         'LayerDirectives':{}},output_dir=str(Path('experiments/kv_cache/build')),project_name='cached_attention')
    assert [n.op_type for n in model.context.ir.logical.nodes]==(['cached_attention'] if args.fused else ['cached_qk','masked_softmax','cached_value_product'])
    print(f'Reference and importer passed: {len(expected)} invocations, output {expected.shape}')
    if args.write or args.x86 or args.aie:
        model.write()
        model.write_inputs(feeds,quantize_in=False)
        print('Generated experiments/kv_cache/build (persistent state lives within one simulator run)')
    for simulator,enabled in (('x86',args.x86),('aie',args.aie)):
        if not enabled: continue
        model.compile() if simulator=='x86' else model.build()
        started=time.perf_counter()
        actual=np.asarray(model.predict(feeds,simulator=simulator,quantize_in=False,dequantize_out=False,
                                        aie_profile=not args.no_profile,aie_trace=args.trace))
        print(f'{simulator} predict wall time (includes host/build overhead): {time.perf_counter()-started:.2f} s')
        actual=actual.reshape(expected.shape)
        delta=actual.astype(np.int64)-expected.astype(np.int64)
        print(f'{simulator}: max code diff={np.abs(delta).max()}, mismatches={np.count_nonzero(delta)}/{delta.size}')
        np.testing.assert_array_equal(actual,expected)
        if simulator=='aie':
            print('First latency is reset/one-key prefill; stage profiles average all 10 calls.')
            print(model.report())
            from .timing import report_workload
            report_workload(Path('experiments/kv_cache/build'),feeds['control'],args.workload)

if __name__=='__main__': main()
