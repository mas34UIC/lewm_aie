"""Stages C/D1: prefix reuse with optional output head, prerecorded inputs, no feedback."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.conditional_block import build_cached_block_model
from aie4ml.onnx_ops.predictor_output import make_predictor_output_model, prepare_parameters
from experiments.predictor_output.reference import fixture as head_fixture
from aie4ml.feedback import port_mapping
from aie4ml.simulation import IOPortLayout
from aie4ml.aie_types import AIEDataType
from experiments.autoregression.test_adapters import read_frames
from experiments.autoregression.timing import completion_times
from experiments.autoregression.diagnostics import aie_flags, archive_diagnostics
from .block_reference import fixture, references, PAIR_MAP

ROOT=Path(__file__).resolve().parent
ITERS=10


def lower(path,params,bias,shared,max_tiles=160,search_builds=1, *, output_params=None):
    graph=(build_cached_block_model(params,bias,shared_prefix=shared) if output_params is None else
           make_predictor_output_model(output_params,block_params=params,bias_q=bias,shared_prefix=shared))
    return from_onnx(graph,{'Part':'xilinx_vek280_base','AIEConfig':{'Iterations':ITERS,
        'MaxTiles':max_tiles,'Optimize':'throughput','SearchBuilds':search_builds},'LayerDirectives':{}},
        output_dir=str(path),project_name='prefix_block'),hashlib.sha256(graph.SerializeToString()).hexdigest()


def analyze_case(path,mode):
    m=json.loads((path/'block_manifest.json').read_text())
    for name,digest in m['input_hashes'].items():
        if hashlib.sha256((path/'data'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('input file changed: '+name)
    actual=np.zeros((10,768),dtype=np.int8);coverage=np.zeros(768,dtype=int);times=[]
    for p in m['outputs']:
        capture=path/f'{mode}simulator_output/data/y_p{p["port"]}.txt'
        values=read_frames(capture,p['elements']);mapping=np.array(p['mapping']);valid=mapping>=0
        actual[:,mapping[valid]]=values[:,valid];coverage[mapping[valid]]+=1
        if mode=='aie':times.append(completion_times(capture,p['elements']))
    if not np.all(coverage==1):raise ValueError('incomplete or overlapping output mapping')
    actual=actual.reshape(10,4,192);expected=np.load(path/'expected.npy')
    delta=np.abs(actual.astype(np.int64)-expected.astype(np.int64))
    lines=[f'{m.get("boundary","block")} / {m["case"]}: max reference difference={delta.max()}, mismatches={np.count_nonzero(delta)}/7680, tolerance=1']
    for i in range(10):lines.append(f'invocation {i+1}: max={delta[i].max()}, mismatches={np.count_nonzero(delta[i])}')
    if times:
        ts=np.max(times,axis=0)
        for i,(t,label) in enumerate(zip(ts,m['controls'])):
            lines.append(f'{i+1}: group/command={label}, complete_ns={t}, interval_ns={None if i==0 else t-ts[i-1]}')
        if m['workload']=='performance':lines.append(f'Ordinary decode spacing ns: {np.diff(ts[3:]).tolist()}')
    lines.append('Prerecorded '+m.get('boundary','block')+' boundary. Mixed intervals are not isolated restore cost or autoregressive latency.')
    if delta.max()>1:raise AssertionError('\n'.join(lines))
    return actual,lines


def compare_pair(shared,independent):
    np.testing.assert_array_equal(shared,independent[PAIR_MAP])
    return 'Exact paired hardware equivalence: PASS (all ten mapped shared outputs, 7680 codes)'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for mode in ('write','x86','aie'):parser.add_argument('--'+mode,action='store_true')
    parser.add_argument('--workload',choices=('equivalence','replacement','performance'),default='equivalence')
    parser.add_argument('--boundary',choices=('block','predictor'),default='block')
    parser.add_argument('--max-tiles',type=int,help='Default 160 for block, 240 for predictor')
    parser.add_argument('--search-builds',type=int,default=1)
    parser.add_argument('--aie-cycle-limit',type=int)
    parser.add_argument('--analyze',type=Path,help='Parent paired/workload build directory')
    parser.add_argument('--simulator',choices=('x86','aie'),default='aie')
    args=parser.parse_args()
    if args.analyze and any((args.write,args.x86,args.aie)):parser.error('analyze cannot launch builds')
    if args.analyze:
        saved=json.loads((args.analyze/'run_manifest.json').read_text())
        args.boundary=saved.get('boundary','block');args.workload=saved['workload']
    flags=aie_flags(args.aie_cycle_limit)
    max_tiles=args.max_tiles if args.max_tiles is not None else (240 if args.boundary=='predictor' else 160)
    modes=[m for m in ('x86','aie') if getattr(args,m)] or ['write']
    if args.analyze:modes=[args.simulator]
    for mode in modes:
        tag=f'{args.boundary}_prefix_{args.workload}_{mode}_{time.time_ns()}'
        root=args.analyze or ROOT/'build'/tag
        archive=ROOT/'results'/tag;archive.parent.mkdir(exist_ok=True)
        models={}
        if args.analyze:
            run=json.loads((root/'run_manifest.json').read_text())
        else:
            params,bias,cases=fixture(args.workload)
            raw_head=head_fixture() if args.boundary=='predictor' else None
            output_params=prepare_parameters(raw_head) if raw_head is not None else None
            ref=references(params,bias,cases,output_params=output_params)
            expected_key='prediction_output' if output_params is not None else 'layer_output'
            root.mkdir(parents=True)
            run=dict(boundary=args.boundary,workload=args.workload,cases=list(cases),pair_map=PAIR_MAP if args.workload=='equivalence' else None,
                     max_tiles=max_tiles,search_builds=args.search_builds,simulator=mode,flags=flags)
            (root/'run_manifest.json').write_text(json.dumps(run,indent=2))
            for name,feeds in cases.items():
                path=root/name;model,digest=lower(path,params,bias,name=='shared',max_tiles,args.search_builds,output_params=output_params)
                model.write();model.write_inputs(feeds,quantize_in=False);models[name]=model
                outputs=[]
                for p in model.context.ir.physical.plan['io_ports']:
                    if p['direction']!='output':continue
                    mapping=port_mapping(IOPortLayout(p['port'],p['tensor'],p['staging'],AIEDataType.from_dict(p['dtype'])))
                    outputs.append(dict(port=p['port'],mapping=mapping,elements=len(mapping)))
                m=dict(case=name,boundary=args.boundary,output_head_metadata=output_params.metadata if output_params is not None else None,workload=args.workload,outputs=outputs,controls=feeds['control'][:,0].tolist(),
                       graph_sha256=digest,input_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (path/'data').glob('ifm_c*.txt')})
                (path/'block_manifest.json').write_text(json.dumps(m,indent=2))
                np.save(path/'expected.npy',ref[name][expected_key]);np.savez(path/'reference.npz',**ref[name])
                np.savez(path/'stimulus.npz',bias=bias,**feeds)
                if raw_head is not None:np.savez(path/'head_fixture.npz',**raw_head)
        print(f'Workload project: {root}',flush=True)
        shutil.copyfile(root/'run_manifest.json',archive.with_suffix('.json'))
        lines=['Generation only; no simulator or numerical hardware gate claimed.'] if mode=='write' else []
        actuals={}
        try:
            for name in run['cases']:
                path=root/name;case_archive=archive.with_name(tag+'_'+name)
                for filename in ('block_manifest.json','expected.npy','reference.npz','stimulus.npz'):
                    shutil.copyfile(path/filename,case_archive.with_name(case_archive.name+'_'+filename))
                if (path/'head_fixture.npz').exists():
                    shutil.copyfile(path/'head_fixture.npz',case_archive.with_name(case_archive.name+'_head_fixture.npz'))
                if mode=='write':continue
                try:
                    if not args.analyze:
                        model=models[name];start=time.perf_counter()
                        model.compile() if mode=='x86' else model.build()
                        lines.append(f'{name}: compile wall seconds={time.perf_counter()-start:.3f}')
                        start=time.perf_counter();model.build(mode+'sim',variables={'AIESIM_FLAGS':flags} if mode=='aie' else None)
                        lines.append(f'{name}: simulation wall seconds={time.perf_counter()-start:.3f}')
                    actual,detail=analyze_case(path,mode);actuals[name]=actual;lines.extend(detail)
                    if mode=='aie':
                        from aie4ml.report import report
                        lines.append(str(report(path)))
                finally:
                    lines.extend(archive_diagnostics(path,case_archive,mode))
                    for p in (path/f'{mode}simulator_output/data').glob('*.txt'):
                        shutil.copyfile(p,case_archive.with_name(case_archive.name+'_'+p.name))
            if mode!='write' and run['workload']=='equivalence':
                if run['pair_map']!=PAIR_MAP:raise ValueError('unexpected correspondence map')
                lines.append(compare_pair(actuals['shared'],actuals['independent']))
            if mode!='write':np.savez(archive.with_suffix('.npz'),**actuals)
        except Exception as error:
            lines.append(f'FAILED: {type(error).__name__}: {error}');raise
        finally:
            archive.with_suffix('.txt').write_text('\n'.join(lines)+'\n')
        print('\n'.join(lines))

if __name__=='__main__':main()
