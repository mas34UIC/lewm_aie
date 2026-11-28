"""Milestone 2B: cached block + final LN + prediction MLP, one persistent launch."""
import argparse
import hashlib
import re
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
from experiments.cached_block.reference import stimulus as prerecorded_stimulus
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


def reuse_predictor_placement(project, baseline):
    """Reuse only a compatible predictor's pinned placement for isolation."""
    def without_locations(text):
        text=re.sub(r'(\b(?:col|row)_placement\s*=\s*)-?\d+',r'\1POSITION',text)
        return re.sub(r'(aie4ml_buffer_location\s+\w+\[[^]]+\]\s*=)\s*\{.*?\};',r'\1 LOCATIONS;',text,flags=re.S)
    for name in ('src/graph_plan.h','src/top_graph.h'):
        if (project/name).read_bytes()!=(baseline/name).read_bytes():
            raise ValueError(f'Baseline predictor structure differs: {name}')
    weights=lambda root:{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'src/weights').glob('*') if p.is_file()}
    if weights(project)!=weights(baseline):raise ValueError('Baseline predictor weights differ')
    name='src/parameters.h'
    if without_locations((project/name).read_text())!=without_locations((baseline/name).read_text()):
        raise ValueError('Baseline predictor parameters differ beyond placement')
    # Both files describe the predictor, not the top-level feedback wrapper.
    for name in ('src/parameters.h','aie_pipeline.json'):
        shutil.copyfile(baseline/name,project/name)
    return {'project':str(baseline.resolve()),'parameters_sha256':hashlib.sha256((project/'src/parameters.h').read_bytes()).hexdigest()}


def write_external_inputs(model, feeds):
    layout=build_io_layout(model)
    # Only the PLIO-gather diagnostic retains ordinary latent input files.
    include_latent=model.context.aie_config['Feedback'].get('Mode')=='plio-gather'
    external=IOLayout({k:v for k,v in layout.inputs.items() if include_latent or k!='x_q'}, {})
    prepared=prepare_inputs(external,feeds,10,quantize=False)
    write_input_files(Path(model.context.project_config.output_dir),external,prepared,model.context.device.plio_width_bits)


def analyze(path, mode, manifest):
    params,raw,bias,feeds=load_fixture(path/'rollout_fixture.npz')
    data=path/f'{mode}simulator_output/data'
    plio_gather=manifest.get('topology')=='plio-gather'
    if plio_gather:
        hashes=manifest.get('external_input_sha256',{})
        if not hashes or any(hashlib.sha256((path/'data'/name).read_bytes()).hexdigest()!=digest for name,digest in hashes.items()):
            raise ValueError('Prerecorded PLIO input files are missing or changed')
        x=feeds['x_q']
    else:
        x=read_frames(data/'feedback_input.txt',768).reshape(10,4,192)
    y=np.zeros((10,768),dtype=np.int8)
    for p in manifest['feedback']['outputs']:
        values=read_frames(data/f'y_p{p["port"]}.txt',p['elements'])
        mapping=np.array(p['mapping']);valid=mapping>=0
        y[:,mapping[valid]]=values[:,valid]
    y=y.reshape(10,4,192)
    checks,delta,drift,replay,autonomous=compare(x,y,params,raw,bias,feeds)
    acyclic=manifest.get('topology','closed-loop')=='acyclic'
    if acyclic:
        checks.pop('live_feedback')
        checks['prerecorded_inputs']=np.array_equal(x,np.load(path/'diagnostic_inputs.npy',allow_pickle=False))
    if plio_gather:
        checks.pop('live_feedback'); checks.pop('seed_inputs')
        checks['supplied_input_files_unchanged']=True
        if manifest.get('observe_source'):
            checks['source_frames_exact']=np.array_equal(read_frames(data/'feedback_input.txt',768).reshape(10,4,192),x)
    lines=[f'{k}: {v}' for k,v in checks.items()]
    if manifest.get('evaluate_fifo_depth'):lines.insert(0,'FIFO EVALUATION: infinite-FIFO diagnostic; timing is not a hardware performance result.')
    if plio_gather:lines.insert(0,'PLIO-GATHER DIAGNOSTIC ONLY: inputs are supplied files, not captured inputs; no autoregression gate.')
    if acyclic:lines.insert(0,'ACYCLIC DIAGNOSTIC ONLY: no live feedback; cannot satisfy milestone 2B.')
    for i in range(10):
        if plio_gather:
            lines.append(f'invocation {i+1}: replay_max={delta[i].max()}, replay_mismatches={np.count_nonzero(delta[i])}/768')
            continue
        lines.append(f'invocation {i+1}: action={ACTION_SCHEDULE[i]}, valid_keys={min(i+1,3)}, replay_max={delta[i].max()}, replay_mismatches={np.count_nonzero(delta[i])}/768, autonomous_drift_max={drift[i].max()}, autonomous_drift_mismatches={np.count_nonzero(drift[i])}/768')
    lines += [f'Output saturation codes: {np.count_nonzero((y==-128)|(y==127))}/{y.size}',
              'Replay owns a persistent software KV cache, not captured hardware KV; LN/cache numerical differences can accumulate.',
              ('Synthetic prerecorded-input diagnostic; not trained-model accuracy or autoregressive validation.' if plio_gather else 'Synthetic quantization agreement is not trained-model accuracy. Autonomous drift is reported separately, not accepted by a widened tolerance.')]
    if mode=='aie' and plio_gather:
        ty=np.max([completion_times(data/f'y_p{p["port"]}.txt',p['elements']) for p in manifest['feedback']['outputs']],axis=0)
        lines += [f'Prediction completion timestamps ns: {ty.tolist()}',
                  f'Prerecorded full-history output spacing ns: {np.diff(ty[2:]).tolist()}',
                  ('Source observer enabled; prerecorded inputs, no feedback response measurement.' if manifest.get('observe_source') else 'No input observer: input-to-output latency and feedback response are not measured.')]
    if mode=='aie' and not plio_gather:
        tx=np.array(completion_times(data/'feedback_input.txt',768))
        ty=np.max([completion_times(data/f'y_p{p["port"]}.txt',p['elements']) for p in manifest['feedback']['outputs']],axis=0)
        first=next(t for t,vs,_ in read_aiesim_output(data/'feedback_input.txt') if vs)
        lines += [f'Observed history initialization to first future prediction ns: {ty[2]-first}']
        lines += [f'invocation {i+1}: input_complete_ns={a}, prediction_complete_ns={b}, observation_gap_ns={b-a}' for i,(a,b) in enumerate(zip(tx,ty))]
        spacing=np.diff(ty[2:])
        label='Prerecorded output' if acyclic else 'Dependent prediction'
        lines += [f'{label} intervals ns: {spacing.tolist()}',f'Mean {label.lower()} interval ns: {spacing.mean()}',
                  f'Output-to-next-input observation gaps ns: {(tx[3:]-ty[2:-1]).tolist()}',
                  ('Acyclic pipeline observations; negative output-to-next-input gaps can reflect overlap.' if acyclic else 'Instrumented single-group closed loop; includes adapter/observer effects, not independent-group throughput.')]
    return dict(inputs=x,outputs=y,replay=replay['prediction_output'],autonomous=autonomous['prediction_output'],replay_delta=delta,drift=drift),checks,lines


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for mode in ('write','x86','aie'):parser.add_argument('--'+mode,action='store_true')
    parser.add_argument('--topology',choices=('closed-loop','acyclic','plio-gather'),default='closed-loop')
    parser.add_argument('--source-inputs',choices=('none','norm','residual','both'),default='none')
    parser.add_argument('--observe-source',action='store_true')
    parser.add_argument('--evaluate-fifo-depth',action='store_true')
    parser.add_argument('--baseline-project',type=Path,help='Reuse compatible predictor placement for PLIO-gather isolation')
    parser.add_argument('--scatter-output',choices=('stream','buffer'),default='stream')
    parser.add_argument('--replay-inputs',type=Path,help='Passing x86 feedback_input text capture, required for acyclic diagnostic')
    parser.add_argument('--compile-only',action='store_true',help='Compile --x86 or --aie, never simulate')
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
    if args.compile_only and (args.analyze or args.write or not (args.x86 or args.aie)):parser.error('compile-only requires --x86 or --aie without write/analyze')
    if not args.analyze and ((args.topology=='acyclic') != (args.replay_inputs is not None)):parser.error('acyclic requires --replay-inputs; closed-loop does not accept it')
    if args.topology=='plio-gather' and args.scatter_output!='stream':parser.error('plio-gather has no scatter; omit --scatter-output')
    if args.baseline_project and (args.topology!='plio-gather' or args.analyze):parser.error('baseline-project is only for generating plio-gather')
    if args.source_inputs!='none' and args.topology!='plio-gather':parser.error('source-inputs requires plio-gather')
    if args.observe_source and args.source_inputs=='none':parser.error('observe-source requires source-inputs')
    if args.evaluate_fifo_depth and (args.x86 or not (args.aie or args.write)):parser.error('evaluate-fifo-depth requires --aie or --write')
    modes=[m for m in ('x86','aie') if getattr(args,m)] or (['write'] if args.write else [])
    if args.analyze:modes=[args.simulator]
    if not modes:
        p,r,b,f=fixture();x,traces=sequence(p,r,b,f)
        print(f'Reference ready: {x.shape}; eight future predictions, three history calls plus seven feedback calls.')
    for mode in modes:
        tag=f'full_block_{args.topology}_{args.scatter_output}_{args.source_inputs}{'_observed' if args.observe_source else ''}{'_fifo' if args.evaluate_fifo_depth else ''}_{mode}_{time.time_ns()}'
        if args.analyze:tag=f'{args.analyze.name}_analysis_{time.time_ns()}'
        path=args.analyze or ROOT/'build'/tag
        archive=ROOT/'results'/tag;archive.parent.mkdir(exist_ok=True)
        if args.analyze:
            manifest=json.loads((path/'feedback_manifest.json').read_text())
        else:
            p,r,b,f=fixture()
            if args.topology=='plio-gather':
                b,f=prerecorded_stimulus('performance')
                x,traces=sequence(p,r,b,f,actual_inputs=f['x_q'])
            else:x,traces=sequence(p,r,b,f)
            model,digest=lower(path,p,r,b,f,args.max_tiles,args.search_builds)
            config=model.context.aie_config['Feedback']
            config.update(Mode=args.topology,ScatterOutput=args.scatter_output,SourceInputs=args.source_inputs,ObserveSource=args.observe_source)
            if args.source_inputs!='none':config['FrameCodes']=f['x_q'].reshape(-1).tolist()
            if args.topology=='acyclic':
                replay_inputs=read_frames(args.replay_inputs,768).reshape(10,4,192)
                if not np.array_equal(replay_inputs[:3],f['x_q'][:3]):raise ValueError('Replay history does not match this fixture')
                config['FrameCodes']=replay_inputs.reshape(-1).tolist()
            model.write();write_external_inputs(model,f)
            baseline_placement=reuse_predictor_placement(path,args.baseline_project) if args.baseline_project else None
            if args.topology=='acyclic':np.save(path/'diagnostic_inputs.npy',replay_inputs)
            save_fixture(path/'rollout_fixture.npz',p,r,b,f)
            np.savez(archive.with_name(tag+'_reference.npz'),inputs=x,**traces)
            manifest={'source_inputs':args.source_inputs,'observe_source':args.observe_source,'evaluate_fifo_depth':args.evaluate_fifo_depth,'baseline_placement':baseline_placement,'topology':args.topology,'scatter_output':args.scatter_output,'compile_only':args.compile_only,
                'input_workload':'ordinary_performance' if args.topology=='plio-gather' else 'rollout',
                'replay_input_sha256':hashlib.sha256(args.replay_inputs.read_bytes()).hexdigest() if args.replay_inputs else None,
                'feedback':feedback_context(model.context),'iterations':10,'action_schedule':None if args.topology=='plio-gather' else ACTION_SCHEDULE,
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
        if (path/'diagnostic_inputs.npy').exists():shutil.copyfile(path/'diagnostic_inputs.npy',archive.with_name(tag+'_diagnostic_inputs.npy'))
        print(f'Project: {path}',flush=True)
        if mode=='write':continue
        wall=['FIFO EVALUATION: diagnostic only; not hardware performance.'] if manifest.get('evaluate_fifo_depth') else []
        if not args.analyze:
            start=time.perf_counter()
            try:
                model.build(variables={'EVALUATE_FIFO_DEPTH':'true'}) if manifest.get('evaluate_fifo_depth') else (model.compile() if mode=='x86' else model.build())
                wall.append(f'build wall seconds: {time.perf_counter()-start:.3f}')
                if args.compile_only:
                    archive.with_suffix('.txt').write_text('Compile-only completed; no simulation or correctness gate claimed.\n'+'\n'.join(wall)+'\n')
                    print('Compile-only completed; no simulation.',flush=True)
                    continue
                start=time.perf_counter(); print(f'Simulator flags: {flags if mode=="aie" else "x86"}',flush=True)
                model.build(mode+'sim',variables={'AIESIM_FLAGS':flags, 'EVALUATE_FIFO_DEPTH':'true' if manifest.get('evaluate_fifo_depth') else 'false'} if mode=='aie' else None)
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
