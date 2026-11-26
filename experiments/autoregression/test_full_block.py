"""Milestone 2B: cached block + final LN + prediction MLP, one persistent launch."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.predictor_output import make_predictor_output_model, prepare_parameters
from aie4ml.feedback import feedback_context
from aie4ml.simulation import build_io_layout, IOLayout, prepare_inputs, write_input_files, read_aiesim_output
from .block_reference import fixture, save_fixture, load_fixture, sequence, compare, ACTION_SCHEDULE
from .test_adapters import read_frames
from .timing import completion_times
from .diagnostics import aie_flags, archive_diagnostics

ROOT=Path(__file__).resolve().parent


def lower(path, params, raw, bias, feeds, max_tiles=240, search_builds=64):
    graph=make_predictor_output_model(prepare_parameters(raw),block_params=params,bias_q=bias)
    model=from_onnx(graph,{'Part':'xilinx_vek280_base','AIEConfig':{'Iterations':10,
        'MaxTiles':max_tiles,'Optimize':'throughput','SearchBuilds':search_builds},'LayerDirectives':{}},
        output_dir=str(path),project_name='full_block_rollout')
    model.context.aie_config['Feedback']={'HistoryTokens':3,'InputTensor':'x_q',
        'SeedCodes':feeds['x_q'][:3].reshape(-1).tolist(),'ForceAdapters':True}
    return model,hashlib.sha256(graph.SerializeToString()).hexdigest()


def write_external_inputs(model, feeds):
    layout=build_io_layout(model)
    # No latent input file is needed: the controller alone drives that boundary.
    external=IOLayout({k:v for k,v in layout.inputs.items() if k!='x_q'}, {})
    prepared=prepare_inputs(external,feeds,10,quantize=False)
    write_input_files(Path(model.context.project_config.output_dir),external,prepared,model.context.device.plio_width_bits)


def analyze(path, mode, manifest):
    params,raw,bias,feeds=load_fixture(path/'rollout_fixture.npz')
    data=path/f'{mode}simulator_output/data'
    x=read_frames(data/'feedback_input.txt',768).reshape(10,4,192)
    y=np.zeros((10,768),dtype=np.int8)
    for p in manifest['feedback']['outputs']:
        values=read_frames(data/f'y_p{p["port"]}.txt',p['elements'])
        mapping=np.array(p['mapping']);valid=mapping>=0
        y[:,mapping[valid]]=values[:,valid]
    y=y.reshape(10,4,192)
    checks,delta,drift,replay,autonomous=compare(x,y,params,raw,bias,feeds)
    lines=[f'{k}: {v}' for k,v in checks.items()]
    for i in range(10):
        lines.append(f'invocation {i+1}: action={ACTION_SCHEDULE[i]}, valid_keys={min(i+1,3)}, replay_max={delta[i].max()}, replay_mismatches={np.count_nonzero(delta[i])}/768, autonomous_drift_max={drift[i].max()}, autonomous_drift_mismatches={np.count_nonzero(drift[i])}/768')
    lines += [f'Output saturation codes: {np.count_nonzero((y==-128)|(y==127))}/{y.size}',
              'Replay owns a persistent software KV cache, not captured hardware KV; LN/cache numerical differences can accumulate.',
              'Synthetic quantization agreement is not trained-model accuracy. Autonomous drift is reported separately, not accepted by a widened tolerance.']
    if mode=='aie':
        tx=np.array(completion_times(data/'feedback_input.txt',768))
        ty=np.max([completion_times(data/f'y_p{p["port"]}.txt',p['elements']) for p in manifest['feedback']['outputs']],axis=0)
        first=next(t for t,vs,_ in read_aiesim_output(data/'feedback_input.txt') if vs)
        lines += [f'Observed history initialization to first future prediction ns: {ty[2]-first}']
        lines += [f'invocation {i+1}: input_complete_ns={a}, prediction_complete_ns={b}, observation_gap_ns={b-a}' for i,(a,b) in enumerate(zip(tx,ty))]
        spacing=np.diff(ty[2:])
        lines += [f'Dependent prediction intervals ns: {spacing.tolist()}',f'Mean dependent prediction interval ns: {spacing.mean()}',
                  f'Output-to-next-input observation gaps ns: {(tx[3:]-ty[2:-1]).tolist()}',
                  'Instrumented single-group closed loop; includes adapter/observer effects, not independent-group throughput.']
    return dict(inputs=x,outputs=y,replay=replay['prediction_output'],autonomous=autonomous['prediction_output'],replay_delta=delta,drift=drift),checks,lines


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for mode in ('write','x86','aie'):parser.add_argument('--'+mode,action='store_true')
    parser.add_argument('--max-tiles',type=int,default=240)
    parser.add_argument('--search-builds',type=int,default=64)
    parser.add_argument('--aie-cycle-limit',type=int)
    parser.add_argument('--display-run-interval-ns',type=int,default=10000)
    parser.add_argument('--hang-detect-time-ns',type=int)
    parser.add_argument('--analyze',type=Path)
    parser.add_argument('--simulator',choices=('aie','x86'),default='aie')
    args=parser.parse_args()
    try:flags=aie_flags(args.aie_cycle_limit,args.display_run_interval_ns,args.hang_detect_time_ns)
    except ValueError as error:parser.error(str(error))
    if args.analyze and any((args.write,args.x86,args.aie)):parser.error('analyze cannot launch a build')
    modes=[m for m in ('x86','aie') if getattr(args,m)] or (['write'] if args.write else [])
    if args.analyze:modes=[args.simulator]
    if not modes:
        p,r,b,f=fixture();x,traces=sequence(p,r,b,f)
        print(f'Reference ready: {x.shape}; eight future predictions, three history calls plus seven feedback calls.')
    for mode in modes:
        tag=f'full_block_{mode}_{time.time_ns()}'
        if args.analyze:tag=f'{args.analyze.name}_analysis_{time.time_ns()}'
        path=args.analyze or ROOT/'build'/tag
        archive=ROOT/'results'/tag;archive.parent.mkdir(exist_ok=True)
        if args.analyze:
            manifest=json.loads((path/'feedback_manifest.json').read_text())
        else:
            p,r,b,f=fixture();x,traces=sequence(p,r,b,f)
            model,digest=lower(path,p,r,b,f,args.max_tiles,args.search_builds)
            model.write();write_external_inputs(model,f)
            save_fixture(path/'rollout_fixture.npz',p,r,b,f)
            np.savez(archive.with_name(tag+'_reference.npz'),inputs=x,**traces)
            manifest={'feedback':feedback_context(model.context),'iterations':10,'action_schedule':ACTION_SCHEDULE,
                'max_tiles':args.max_tiles,'search_builds':args.search_builds,'onnx_sha256':digest,
                'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'git_status':subprocess.check_output(['git','status','--short'],text=True),
                'aiesim_flags':flags if mode=='aie' else None,'aie_cycle_limit':args.aie_cycle_limit,
                'io_ports':model.context.ir.physical.to_dict()['plan']['io_ports'],
                'external_input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (path/'data').glob('ifm_c*.txt')},
                'reference_saturation':{k:int(np.count_nonzero((v==-128)|(v==127))) for k,v in traces.items() if v.dtype==np.int8}}
            (path/'feedback_manifest.json').write_text(json.dumps(manifest,indent=2))
        archive.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
        shutil.copyfile(path/'rollout_fixture.npz',archive.with_name(tag+'_fixture.npz'))
        print(f'Project: {path}',flush=True)
        if mode=='write':continue
        wall=[]
        if not args.analyze:
            start=time.perf_counter()
            try:
                model.compile() if mode=='x86' else model.build()
                wall.append(f'build wall seconds: {time.perf_counter()-start:.3f}')
                start=time.perf_counter(); print(f'Simulator flags: {flags if mode=="aie" else "x86"}',flush=True)
                model.build(mode+'sim',variables={'AIESIM_FLAGS':flags} if mode=='aie' else None)
                wall.append(f'simulation wall seconds: {time.perf_counter()-start:.3f}')
            finally:
                archive_diagnostics(path,archive,mode)
                for capture in (path/f'{mode}simulator_output/data').glob('*.txt'):
                    shutil.copyfile(capture,archive.with_name(tag+'_'+capture.name))
        for capture in (path/f'{mode}simulator_output/data').glob('*.txt'):
            shutil.copyfile(capture,archive.with_name(tag+'_'+capture.name))
        diagnostics=archive_diagnostics(path,archive,mode)
        archive.with_suffix('.txt').write_text('\n'.join(diagnostics+wall)+'\n')
        arrays,checks,lines=analyze(path,mode,manifest)
        if args.analyze:lines.insert(0,f'Analysis only: {path}; no new simulation')
        np.savez(archive.with_suffix('.npz'),**arrays)
        archive.with_suffix('.txt').write_text('\n'.join(lines+diagnostics+wall)+'\n')
        print('\n'.join(lines+diagnostics+wall))
        if not all(checks.values()):raise AssertionError('Full-block rollout mismatch: inspect replay and drift; do not widen tolerance')


if __name__=='__main__':main()
