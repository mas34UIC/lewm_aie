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
from aie4ml.onnx_ops.conditional_block import build_cached_block_model, BOUNDARIES
from experiments.kv_cache.timing import report_workload
from .reference import parameters, stimulus, sequence, ITERS

ROOT=Path(__file__).resolve().parent


def clean_build(path):
    root=(ROOT/'build').resolve(); path=path.resolve()
    if not path.is_relative_to(root) or path==root: raise ValueError('unsafe cleanup path')
    if path.exists(): shutil.rmtree(path)


def lower(graph,path,max_tiles=160):
    return from_onnx(graph,{'Part':'xilinx_vek280_base','AIEConfig':{'Iterations':ITERS,
          'MaxTiles':max_tiles,'Optimize':'throughput','SearchBuilds':64},'LayerDirectives':{}},output_dir=str(path),project_name='cached_block')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entry',choices=('projection','block'),default='block')
    parser.add_argument('--boundary',choices=BOUNDARIES,default='layer_output')
    parser.add_argument('--workload',choices=('performance','regression'),default='performance')
    for flag in ('write','x86','aie','trace','no-profile'): parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--max-tiles',type=int,default=160)
    args=parser.parse_args()
    params=parameters();bias,feeds=stimulus(args.workload)
    graph=build_cached_block_model(params,bias,entry=args.entry,boundary=args.boundary)
    traces=sequence(feeds,params,bias,args.entry);expected=traces[args.boundary]
    print(f'Reference passed: {expected.shape}; boundary saturation codes={np.count_nonzero((expected==-128)|(expected==127))}')
    active={v.name for v in graph.graph.input};inputs={k:v for k,v in feeds.items() if k in active}
    modes=[s for s in ('x86','aie') if getattr(args,s)] or (['write'] if args.write else [])
    for mode in modes:
        tag=f'{args.entry}_{args.boundary}_{args.workload}_{mode}'
        path=ROOT/'build'/tag
        clean_build(path)
        model=lower(graph,path,args.max_tiles);model.write();model.write_inputs(inputs,quantize_in=False)
        stamp=time.time_ns();results=ROOT/'results';results.mkdir(exist_ok=True)
        archive=results/f'{tag}_{stamp}'
        commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()
        metadata={**vars(args),'iterations':ITERS,'seed':731,'commit':commit,
                  'onnx_sha256':hashlib.sha256(graph.SerializeToString()).hexdigest(),
                  'git_status':subprocess.run(['git','status','--short'],capture_output=True,text=True).stdout}
        archive.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
        np.savez(archive.with_suffix('.npz'),**traces)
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
        tolerance=0 if args.entry=='projection' else 1
        np.savez(archive.with_name(archive.name+'_comparison.npz'),actual=actual,expected=expected,delta=delta)
        with archive.with_suffix('.txt').open('w') as log, contextlib.redirect_stdout(log):
            print(f'build wall {build_time:.2f}s; predict wall {predict_time:.2f}s (includes host overhead)')
            print(f'{mode}: max code diff={delta.max()}, mismatches={np.count_nonzero(delta)}/{delta.size}, tolerance={tolerance}')
            for i,row in enumerate(delta): print(f'invocation {i+1}: max={row.max()}, mismatches={np.count_nonzero(row)}')
            if mode=='aie':
                print('First latency: reset/one-key prefill. Stage profiles average all ten calls.')
                print(model.report());report_workload(path,feeds['control'],args.workload)
        print(archive.with_suffix('.txt').read_text())
        if (path/'log').exists(): shutil.copyfile(path/'log',archive.with_suffix('.log'))
        if delta.max()>tolerance: raise AssertionError('Boundary mismatch; inspect saved arrays. Do not widen tolerance.')

if __name__=='__main__': main()
