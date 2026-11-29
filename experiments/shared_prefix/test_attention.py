"""Small modular prefix benchmark. No compiler/simulator unless explicitly requested."""
import argparse
import json
import shutil
import time
from pathlib import Path
import numpy as np
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.cached_attention import make_cached_attention_model
from aie4ml.feedback import port_mapping
from aie4ml.simulation import IOPortLayout
from aie4ml.aie_types import AIEDataType
from experiments.autoregression.test_adapters import read_frames
from experiments.autoregression.timing import completion_times
from experiments.autoregression.diagnostics import aie_flags, archive_diagnostics
from experiments.kv_cache.reference import quantize_relative_bias
from .protocol import command, replay

ROOT=Path(__file__).resolve().parent
ITERS=10

def stimulus(workload='regression'):
    rng=np.random.default_rng(974)
    bias=quantize_relative_bias(rng.normal(0,.3,(16,3)))
    qkv=rng.integers(-48,49,(10,4,3072),dtype=np.int8)
    qkv[:2]=qkv[:2,:1]
    schedule=[(0,1),(0,command('save',1)),(0,command('restore',1))]+[(0,0)]*7
    if workload=='regression':
        schedule=[(0,1),(0,command('save',1)),(0,command('restore',1)),(0,0),
                  (1,command('restore',1)),(1,0),(0,command('restore',1)),
                  (0,1),(0,command('save',2)),(1,command('restore',2))]
        qkv[6]=qkv[2];qkv[7:9]=qkv[7:9,:1]
    if workload=='replacement':
        schedule=[(0,1),(0,command('save',1)),(1,command('restore',1)),
                  (0,1),(0,command('save',2)),(1,0),(0,command('restore',2)),
                  (0,0),(1,command('restore',2)),(1,0)]
        qkv[3:5]=qkv[3:5,:1]
    controls=np.array([[x]*4 for x in schedule],dtype=np.int32)
    expected,labels=replay(bias,qkv,controls)
    if workload=='regression':np.testing.assert_array_equal(expected[2],expected[6])
    return bias,dict(qkv_q=qkv,control=controls),expected,labels


def analyze(path,mode):
    manifest=json.loads((path/'prefix_manifest.json').read_text())
    expected=np.load(path/'expected.npy');actual=np.zeros((10,4096),dtype=np.int8)
    times=[]
    for p in manifest['outputs']:
        capture=path/f'{mode}simulator_output/data/y_p{p["port"]}.txt'
        values=read_frames(capture,p['elements']);mapping=np.array(p['mapping']);valid=mapping>=0
        actual[:,mapping[valid]]=values[:,valid]
        if mode=='aie':times.append(completion_times(capture,p['elements']))
    actual=actual.reshape(expected.shape)
    delta=actual.astype(np.int64)-expected.astype(np.int64)
    lines=[f'{mode}: max code difference={np.abs(delta).max()}, mismatches={np.count_nonzero(delta)}/{actual.size}',
           'Ten token invocations; save-after/restore-before are fused with token attention.',
           'Snapshot payload: 2048B per K/V lane; 16384B total added, excluding metadata.',
           'Mixed prerecorded workload; output spacing is NOT autoregressive response or isolated copy cost.']
    if times:
        ts=np.max(times,axis=0)
        for i,(t,label) in enumerate(zip(ts,manifest['labels'])):
            lines.append(f'{i+1}: {label}, complete_ns={t}, interval_ns={None if i==0 else t-ts[i-1]}')
        if manifest['workload']=='performance':
            lines.append(f'Ordinary full-history spacing after restore ns: {np.diff(ts[3:]).tolist()}')
    np.testing.assert_array_equal(actual,expected)
    return lines


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for mode in ('write','x86','aie'):parser.add_argument('--'+mode,action='store_true')
    parser.add_argument('--workload',choices=('regression','replacement','performance'),default='regression')
    parser.add_argument('--analyze',type=Path)
    parser.add_argument('--simulator',choices=('x86','aie'),default='aie')
    parser.add_argument('--aie-cycle-limit',type=int)
    args=parser.parse_args()
    if args.analyze and (args.write or args.x86 or args.aie):parser.error('analyze cannot launch simulation')
    flags=aie_flags(args.aie_cycle_limit)
    modes=[m for m in ('x86','aie') if getattr(args,m)] or ['write']
    if args.analyze:modes=[args.simulator]
    for mode in modes:
        tag=f'prefix_{args.workload}_{mode}_{time.time_ns()}'
        path=args.analyze or ROOT/'build'/tag
        archive=ROOT/'results'/tag;archive.parent.mkdir(exist_ok=True)
        if not args.analyze:
            bias,feeds,expected,labels=stimulus(args.workload)
            model=from_onnx(make_cached_attention_model(bias,shared_prefix=True),
                {'Part':'xilinx_vek280_base','AIEConfig':{'Iterations':ITERS,'MaxTiles':16,'Optimize':'throughput'},'LayerDirectives':{}},output_dir=str(path),project_name='prefix_attention')
            model.write();model.write_inputs(feeds,quantize_in=False)
            outputs=[]
            for p in model.context.ir.physical.plan['io_ports']:
                if p['direction']!='output':continue
                mapping=port_mapping(IOPortLayout(p['port'],p['tensor'],p['staging'],AIEDataType.from_dict(p['dtype'])))
                outputs.append(dict(port=p['port'],mapping=mapping,elements=len(mapping)))
            manifest=dict(outputs=outputs,labels=labels,workload=args.workload,iterations=10,aiesim_flags=flags)
            (path/'prefix_manifest.json').write_text(json.dumps(manifest,indent=2))
            np.save(path/'expected.npy',expected);np.savez(path/'stimulus.npz',bias=bias,**feeds)
        print(f'Project: {path}',flush=True)
        for name in ('prefix_manifest.json','expected.npy','stimulus.npz'):
            shutil.copyfile(path/name,archive.with_name(tag+'_'+name))
        if mode=='write':continue
        lines=[]
        try:
            if not args.analyze:
                start=time.perf_counter();model.compile() if mode=='x86' else model.build()
                lines.append(f'compile wall seconds: {time.perf_counter()-start:.3f}')
                start=time.perf_counter();model.build(mode+'sim',variables={'AIESIM_FLAGS':flags} if mode=='aie' else None)
                lines.append(f'simulation wall seconds: {time.perf_counter()-start:.3f}')
            lines.extend(analyze(path,mode))
            if mode=='aie':
                from aie4ml.report import report
                lines.append(str(report(path)))
                lines.append('Report aggregates this workload; save/restore cost is not isolated. Use labeled invocation timings above.')
        except Exception as error:
            lines.append(f'FAILED: {type(error).__name__}: {error}')
            raise
        finally:
            lines.extend(archive_diagnostics(path,archive,mode))
            for p in (path/f'{mode}simulator_output/data').glob('*.txt'):
                shutil.copyfile(p,archive.with_name(tag+'_'+p.name))
            archive.with_suffix('.txt').write_text('\n'.join(lines)+'\n')
        print('\n'.join(lines))

if __name__=='__main__':main()
