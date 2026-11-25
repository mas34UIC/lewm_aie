"""VM generation by default; simulation requires explicit --x86/--aie."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.predictor_output import make_predictor_output_model, prepare_parameters, BOUNDARIES
from experiments.kv_cache.timing import report_workload
from experiments.cached_block.reference import parameters, stimulus, sequence as block_sequence, ITERS
from .reference import fixture, load_fixture, sequence, inputs as head_inputs

ROOT=Path(__file__).resolve().parent


def clean_build(path):
    root=(ROOT/'build').resolve(); path=path.resolve()
    if not path.is_relative_to(root) or path==root: raise ValueError('unsafe cleanup path')
    if path.exists(): shutil.rmtree(path)


def lower(graph,path,max_tiles=160):
    return from_onnx(graph,{'Part':'xilinx_vek280_base','AIEConfig':{'Iterations':ITERS,
          'MaxTiles':max_tiles,'Optimize':'throughput','SearchBuilds':64},'LayerDirectives':{}},output_dir=str(path),project_name='predictor_output')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entry',choices=('head','integrated'),default='head')
    parser.add_argument('--boundary',choices=BOUNDARIES,default='prediction_output')
    parser.add_argument('--workload',choices=('performance','regression'),default='performance')
    for flag in ('write','x86','aie','trace','no-profile'): parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--max-tiles',type=int)
    parser.add_argument('--parameters',type=Path,help='NPZ float parameters before BatchNorm folding')
    parser.add_argument('--search-builds',type=int,default=64)
    args=parser.parse_args()
    if args.max_tiles is None: args.max_tiles=160 if args.entry=='head' else 240
    raw=load_fixture(args.parameters) if args.parameters else fixture()
    params=prepare_parameters(raw)
    bias,feeds=stimulus(args.workload)
    if args.entry=='head':
        feeds={'x_q':head_inputs()}
        source=feeds['x_q'];block_params=None
    else:
        block_params=parameters()
        source=block_sequence(feeds,block_params,bias)['layer_output']
    graph=make_predictor_output_model(params,boundary=args.boundary,block_params=block_params,bias_q=bias)
    traces=sequence(source,params);expected=traces[args.boundary]
    print(f'Reference ready: {expected.shape}; BatchNorm epsilon remains 1e-5 (folded offline)')
    active={v.name for v in graph.graph.input};inputs={k:v for k,v in feeds.items() if k in active}
    modes=[s for s in ('x86','aie') if getattr(args,s)] or (['write'] if args.write else [])
    for mode in modes:
        tag=f'{args.entry}_{args.boundary}_{args.workload}_{mode}'
        path=ROOT/'build'/tag
        clean_build(path)
        model=lower(graph,path,args.max_tiles)
        model.context.aie_config['SearchBuilds']=args.search_builds
        model.write();model.write_inputs(inputs,quantize_in=False)
        stamp=time.time_ns();results=ROOT/'results';results.mkdir(exist_ok=True)
        archive=results/f'{tag}_{stamp}'
        commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()
        metadata={**vars(args),'parameters':str(args.parameters) if args.parameters else None,
                  'parameter_quantization':params.metadata,'iterations':ITERS,'seed':884,'commit':commit,
                  'onnx_sha256':hashlib.sha256(graph.SerializeToString()).hexdigest(),
                  'git_status':subprocess.run(['git','status','--short'],capture_output=True,text=True).stdout}
        archive.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
        np.savez(archive.with_suffix('.npz'),**traces)
        np.savez(archive.with_name(archive.name+'_parameters.npz'),**raw)
        np.savez(archive.with_name(archive.name+'_inputs.npz'),**feeds)
        metadata['saturation_codes']={name:int(np.count_nonzero((value==-128)|(value==127))) for name,value in traces.items() if value.dtype==np.int8}
        archive.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
        if mode=='write': continue
        started=time.perf_counter()
        model.compile() if mode=='x86' else model.build()
        build_time=time.perf_counter()-started
        started=time.perf_counter()
        actual=np.asarray(model.predict(inputs,simulator=mode,quantize_in=False,dequantize_out=False,
                    aie_profile=not args.no_profile,aie_trace=args.trace)).reshape(expected.shape)
        predict_time=time.perf_counter()-started
        delta=np.abs(actual.astype(np.int64)-expected.astype(np.int64))
        tolerance=1
        np.savez(archive.with_name(archive.name+'_comparison.npz'),actual=actual,expected=expected,delta=delta)
        with archive.with_suffix('.txt').open('w') as log, contextlib.redirect_stdout(log):
            print(f'build wall {build_time:.2f}s; predict wall {predict_time:.2f}s (includes host overhead)')
            print(f'{mode}: max code diff={delta.max()}, mismatches={np.count_nonzero(delta)}/{delta.size}, tolerance={tolerance}')
            for i,row in enumerate(delta): print(f'invocation {i+1}: max={row.max()}, mismatches={np.count_nonzero(row)}')
            if mode=='aie':
                print('Stage profiles average all ten calls; prerecorded inputs, no autoregression.')
                print(model.report())
                if args.entry=='integrated': report_workload(path,feeds['control'],args.workload)
        print(archive.with_suffix('.txt').read_text())
        if (path/'log').exists(): shutil.copyfile(path/'log',archive.with_suffix('.log'))
        if delta.max()>tolerance: raise AssertionError('Boundary mismatch; inspect saved arrays. Do not widen tolerance.')

if __name__=='__main__': main()
