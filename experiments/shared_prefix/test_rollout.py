"""D2 full predictor feedback; run only after the dense reseed workstation gate."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from aie4ml.feedback import feedback_context
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.predictor_output import make_predictor_output_model, prepare_parameters
from aie4ml.simulation import read_aiesim_output
from experiments.autoregression.block_reference import save_fixture, load_fixture
from experiments.autoregression.test_full_block import write_external_inputs
from experiments.autoregression.test_adapters import read_frames
from experiments.autoregression.timing import completion_times
from experiments.autoregression.diagnostics import aie_flags, archive_diagnostics
from .rollout_reference import fixture, sequence, compare, schedule_for

ROOT=Path(__file__).resolve().parent


def lower(path,p,r,b,f,case,search_builds=1):
    graph=make_predictor_output_model(prepare_parameters(r),block_params=p,bias_q=b,shared_prefix=case=='shared')
    model=from_onnx(graph,{'Part':'xilinx_vek280_base','AIEConfig':{'Iterations':10,
        'MaxTiles':240,'Optimize':'throughput','SearchBuilds':search_builds},'LayerDirectives':{}},
        output_dir=str(path),project_name='prefix_rollout')
    model.context.aie_config['Feedback']={'HistoryTokens':3,'InputTensor':'x_q',
        'SeedCodes':f['x_q'][:3].reshape(-1).tolist(),'SeedSchedule':schedule_for(case),'ForceAdapters':True}
    return model,hashlib.sha256(graph.SerializeToString()).hexdigest()


def analyze(path,mode,m):
    p,r,b,f=load_fixture(path/'rollout_fixture.npz');data=path/f'{mode}simulator_output/data'
    for name,digest in m['external_hashes'].items():
        if hashlib.sha256((path/'data'/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed external inputs: '+name)
    x=read_frames(data/'feedback_input.txt',768).reshape(10,4,192)
    y=np.zeros((10,768),dtype=np.int8);coverage=np.zeros(768,dtype=int);times=[]
    for port in m['feedback']['outputs']:
        capture=data/f'y_p{port["port"]}.txt';values=read_frames(capture,port['elements'])
        mapping=np.array(port['mapping']);valid=mapping>=0
        y[:,mapping[valid]]=values[:,valid];coverage[mapping[valid]]+=1
        if mode=='aie':times.append(completion_times(capture,port['elements']))
    if not np.all(coverage==1):raise ValueError('Incomplete/overlapping prediction mapping')
    y=y.reshape(10,4,192)
    checks,delta,drift,replay,auto=compare(x,y,p,r,b,f,m['case'])
    lines=[f'{k}: {v}' for k,v in checks.items()]
    lines += [f'invocation {i+1}: control={f["control"][i,0].tolist()}, seed_index={schedule_for(m["case"])[i]}, replay_max={delta[i].max()}, drift_max={drift[i].max()}' for i in range(10)]
    lines += [f'Replay mismatches={np.count_nonzero(delta)}/7680, max={delta.max()}, tolerance=1',
              f'Autonomous drift max={drift.max()}; reported separately, not a relaxed tolerance',
              f'Output saturation codes={np.count_nonzero((y==-128)|(y==127))}/7680']
    arrays=dict(inputs=x,outputs=y,replay=replay['prediction_output'],autonomous=auto['prediction_output'],
                case=np.array(m['case']),simulator=np.array(mode))
    if mode=='aie':
        tx=np.array(completion_times(data/'feedback_input.txt',768));ty=np.max(times,axis=0)
        starts=[];count=0
        for t,values,_ in read_aiesim_output(data/'feedback_input.txt'):
            if values:
                if count%768==0:starts.append(t)
                count+=len(values)
        if len(starts)!=10:raise ValueError('Input beats do not align to frame starts')
        feedback=np.array([i for i,s in enumerate(schedule_for(m['case'])) if s<0])
        arrays.update(input_complete_ns=tx,prediction_complete_ns=ty,input_start_ns=np.array(starts))
        lines += [f'Common history processing observation ns: {ty[1]-starts[0]}',
                  f'Initialization through first candidate prediction ns: {ty[2]-starts[0]}',
                  f'Input-complete to prediction-complete gaps ns: {(ty-tx).tolist()}',
                  f'Within-group dependent prediction spacing ns: {(ty[feedback]-ty[feedback-1]).tolist()}',
                  f'Feedback output-to-next-input gaps ns: {(tx[feedback]-ty[feedback-1]).tolist()}']
        for i in ([2,6] if m['case']=='shared' else [2]):
            lines.append(f'Candidate initialization call {i+1}, input-first-beat to prediction-complete ns: {ty[i]-starts[i]}')
        if m['case']=='shared':lines.append(f'Group switch prediction interval ns (excluded from decode): {ty[6]-ty[5]}')
    lines.append('Instrumented sequential groups; fused restore/token processing, not isolated copy cost or pipelined throughput. Synthetic fixtures are not trained-model accuracy.')
    return arrays,checks,lines


def compare_baselines(shared,group0,group1):
    for baseline,selection in [(group0,slice(2,6)),(group1,slice(6,10))]:
        for key in ('inputs','outputs'):
            np.testing.assert_array_equal(shared[key][selection],baseline[key][2:6])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for mode in ('write','x86','aie'):parser.add_argument('--'+mode,action='store_true')
    parser.add_argument('--case',choices=('shared','group0','group1'),default='shared')
    parser.add_argument('--search-builds',type=int,default=1)
    parser.add_argument('--aie-cycle-limit',type=int)
    parser.add_argument('--analyze',type=Path);parser.add_argument('--simulator',choices=('x86','aie'),default='aie')
    parser.add_argument('--compare',type=Path,nargs=3,metavar=('SHARED_NPZ','GROUP0_NPZ','GROUP1_NPZ'))
    args=parser.parse_args()
    if args.compare:
        if args.analyze or any((args.write,args.x86,args.aie)):parser.error('compare is analysis only')
        with np.load(args.compare[0]) as s,np.load(args.compare[1]) as a,np.load(args.compare[2]) as b:
            if [str(d['case']) for d in (s,a,b)]!=['shared','group0','group1']:
                raise ValueError('Expected shared, group0, group1 analysis archives in that order')
            if len({str(d['simulator']) for d in (s,a,b)})!=1:
                raise ValueError('Compare archives from the same simulator')
            compare_baselines(s,a,b)
            print('Exact independent/shared hardware trajectories: PASS (both groups)')
            if all('prediction_complete_ns' in d for d in (s,a,b)):
                shared=s['prediction_complete_ns'][6]-s['input_start_ns'][6]
                independent=b['prediction_complete_ns'][2]-b['input_start_ns'][0]
                print(f'Group1 observed initialization: shared={shared} ns, independent={independent} ns, difference={independent-shared} ns')
                print('Excludes one-time shared history; instrumented observations, not isolated snapshot cost.')
        return
    if args.analyze and any((args.write,args.x86,args.aie)):parser.error('analyze cannot build')
    flags=aie_flags(args.aie_cycle_limit)
    modes=[m for m in ('x86','aie') if getattr(args,m)] or ['write']
    if args.analyze:modes=[args.simulator]
    for mode in modes:
        tag=f'prefix_rollout_{args.case}_{mode}_{time.time_ns()}';path=args.analyze or ROOT/'build'/tag
        archive=ROOT/'results'/tag;archive.parent.mkdir(exist_ok=True)
        if args.analyze:m=json.loads((path/'feedback_manifest.json').read_text())
        else:
            p,r,b,f=fixture(args.case);x,ref=sequence(p,r,b,f,args.case)
            model,digest=lower(path,p,r,b,f,args.case,args.search_builds);model.write();write_external_inputs(model,f)
            save_fixture(path/'rollout_fixture.npz',p,r,b,f)
            np.savez(path/'reference.npz',inputs=x,**ref)
            m=dict(case=args.case,feedback=feedback_context(model.context),onnx_sha256=digest,simulator=mode,
                   flags=flags,controls=f['control'][:,0].tolist(),conditioning_rows=list(range(10)),
                   external_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (path/'data').glob('ifm_c*.txt')})
            (path/'feedback_manifest.json').write_text(json.dumps(m,indent=2))
        archive.with_suffix('.json').write_text(json.dumps(m,indent=2))
        for name in ('rollout_fixture.npz','reference.npz'):shutil.copyfile(path/name,archive.with_name(tag+'_'+name))
        print(f'Project: {path}',flush=True)
        if mode=='write':continue
        lines=[]
        try:
            if not args.analyze:
                start=time.perf_counter();model.compile() if mode=='x86' else model.build()
                lines.append(f'Compile wall seconds: {time.perf_counter()-start:.3f}')
                start=time.perf_counter();model.build(mode+'sim',variables={'AIESIM_FLAGS':flags} if mode=='aie' else None)
                lines.append(f'Simulation wall seconds: {time.perf_counter()-start:.3f}')
            arrays,checks,detail=analyze(path,mode,m);lines+=detail
            np.savez(archive.with_suffix('.npz'),**arrays)
            if not all(checks.values()):raise AssertionError('D2 numerical gate failed; do not widen tolerance')
            if mode=='aie':
                from aie4ml.report import report
                lines.append(str(report(path)))
        except Exception as error:
            lines.append(f'FAILED: {type(error).__name__}: {error}');raise
        finally:
            lines+=archive_diagnostics(path,archive,mode)
            for capture in (path/f'{mode}simulator_output/data').glob('*.txt'):shutil.copyfile(capture,archive.with_name(tag+'_'+capture.name))
            archive.with_suffix('.txt').write_text('\n'.join(lines)+'\n')
        print('\n'.join(lines))

if __name__=='__main__':main()
