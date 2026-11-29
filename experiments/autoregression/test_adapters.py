"""Milestone 2A: larger dense feedback boundary; explicit workstation gates."""
import argparse
import json
from pathlib import Path
import time
import subprocess
import hashlib
import numpy as np
from onnx import helper, TensorProto
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.conditional_block import GraphParts, DenseParams, add_dq, add_dense
from aie4ml.feedback import feedback_context, seed_schedule
from aie4ml.simulation import read_aiesim_output
from .reference import transform
from .timing import completion_times
from .diagnostics import aie_flags, archive_diagnostics

ROOT = Path(__file__).resolve().parent
ITERS = 10


def seeds():
    return np.random.default_rng(1901).integers(-31, 32, (3,4,192), dtype=np.int8)


def sequence(schedule=None):
    schedule = seed_schedule(schedule)
    xs, ys = [], []
    for i in range(ITERS):
        x = seeds()[schedule[i]] if schedule[i] >= 0 else ys[-1]
        xs.append(x.copy()); ys.append(transform(x))
    return np.stack(xs), np.stack(ys)


def graph():
    parts = GraphParts([], [], [])
    weights = np.zeros((192,192), dtype=np.int8)
    for j in range(192): weights[j,(j-1)%192] = -64 if j%2==0 else 64
    x = add_dq(parts,'x_q',-4,'input')
    y = add_dense(parts,x,DenseParams(weights,-6,None),'transform',-4,x_exp=-4)
    graph = helper.make_model(helper.make_graph(parts.nodes,'adapter_dense',
        [helper.make_tensor_value_info('x_q',TensorProto.INT8,[4,192])],
        [helper.make_tensor_value_info(y,TensorProto.FLOAT,[4,192])], initializer=parts.initializers),
        opset_imports=[helper.make_operatorsetid('',17)],ir_version=9)
    return graph


def lower(path, tiles=6, schedule=None):
    model = from_onnx(graph(), {'Part':'xilinx_vek280_base','AIEConfig':{'Iterations':10,
        'MaxTiles':tiles,'Optimize':'throughput','SearchBuilds':64},'LayerDirectives':{}},
        output_dir=str(path),project_name='adapter_dense')
    model.context.aie_config['Feedback'] = {'HistoryTokens':3,'SeedCodes':seeds().reshape(-1).tolist(),
        'InputTensor':'x_q','ForceAdapters':True,'SeedSchedule':seed_schedule(schedule)}
    return model


def read_frames(path, count):
    values = [int(v) for _,vs,_ in read_aiesim_output(path) for v in vs]
    if len(values) != 10*count or any(v < -128 or v > 127 for v in values):
        raise ValueError(f'{path}: expected ten complete signed int8 frames of {count} values, got {len(values)}')
    return np.array(values,dtype=np.int8).reshape(10,count)


def analyze(path, mode, manifest):
    data = path/f'{mode}simulator_output/data'
    f = manifest['feedback']
    x = read_frames(data/'feedback_input.txt',768).reshape(10,4,192)
    y = np.zeros((10,768),dtype=np.int8)
    for p in f['outputs']:
        values = read_frames(data/f'y_p{p["port"]}.txt',p['elements'])
        mapping = np.array(p['mapping']); valid = mapping >= 0
        y[:,mapping[valid]] = values[:,valid]
    y = y.reshape(10,4,192)
    schedule = seed_schedule(f.get('seed_schedule'))
    ex, ey = sequence(schedule)
    injected = [i for i,s in enumerate(schedule) if s >= 0]
    feedback = np.array([i for i,s in enumerate(schedule) if s == -1],dtype=int)
    checks = {'seed_inputs':np.array_equal(x[injected],ex[injected]), 'live_feedback':np.array_equal(x[feedback],y[feedback-1]),
        'dense_replay':np.array_equal(y,transform(x)), 'trajectory':np.array_equal(y,ey)}
    lines = [f'{k}: {v}' for k,v in checks.items()]
    if mode == 'aie':
        tx = np.array(completion_times(data/'feedback_input.txt',768))
        ty = np.max([completion_times(data/f'y_p{p["port"]}.txt',p['elements']) for p in f['outputs']],axis=0)
        lines += [f'invocation {i+1}: input_observed_ns={a}, prediction_observed_ns={b}, observation_gap_ns={b-a}' for i,(a,b) in enumerate(zip(tx,ty))]
        lines += [f'Feedback prediction spacing ns: {(ty[feedback]-ty[feedback-1]).tolist()}',
                  f'Output-to-next-input observation gaps ns: {(tx[feedback]-ty[feedback-1]).tolist()}']
    lines += ['Instrumented observations include gather/scatter and multicast overhead. Logical dense tile budget excludes wrapper kernels.']
    return x,y,checks,lines


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for mode in ('write','x86','aie'): parser.add_argument('--'+mode,action='store_true')
    parser.add_argument('--reseed',action='store_true',help='D2 schedule: inject seed 2 again at call 7')
    parser.add_argument('--tiles',type=int,choices=(6,12),default=6)
    parser.add_argument('--aie-cycle-limit',type=int,help='Optional diagnostic cycle cap; omitted by default')
    parser.add_argument('--display-run-interval-ns',type=int,default=10000,help='Simulated ns between timestamps; 0 disables')
    parser.add_argument('--hang-detect-time-ns',type=int,help='Optional all-core stall detection interval; -1 disables simulator hang detection')
    parser.add_argument('--analyze',type=Path)
    parser.add_argument('--simulator',choices=('x86','aie'),default='aie')
    args=parser.parse_args()
    try:
        flags=aie_flags(args.aie_cycle_limit,args.display_run_interval_ns,args.hang_detect_time_ns)
    except ValueError as error:
        parser.error(str(error))
    if args.analyze and any((args.write,args.x86,args.aie)): parser.error('analyze cannot launch a build')
    modes=[m for m in ('x86','aie') if getattr(args,m)] or (['write'] if args.write else [])
    if args.analyze: modes=[args.simulator]
    for mode in modes:
        tag=f'adapters_{args.tiles}_{"reseed_" if args.reseed else ""}{mode}_{time.time_ns()}'
        if args.analyze: tag=f'{args.analyze.name}_analysis_{time.time_ns()}'
        path=args.analyze or ROOT/'build'/tag
        archive=ROOT/'results'/tag; archive.parent.mkdir(exist_ok=True)
        if args.analyze:
            manifest=json.loads((path/'feedback_manifest.json').read_text())
        else:
            model=lower(path,args.tiles,[0,1,2,-1,-1,-1,2,-1,-1,-1] if args.reseed else None); model.write()
            manifest={'feedback':feedback_context(model.context),'tiles':args.tiles,'iterations':10,
                      'aie_cycle_limit':args.aie_cycle_limit,'mode':mode,
                      'display_run_interval_ns':args.display_run_interval_ns,'hang_detect_time_ns':args.hang_detect_time_ns,
                      'aiesim_flags':flags if mode=='aie' else None,
                      'simulator_command':f'aiesimulator --pkg-dir=./Work {flags}' if mode=='aie' else None,
                      'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                      'git_status':subprocess.check_output(['git','status','--short'],text=True),
                      'onnx_sha256':hashlib.sha256(graph().SerializeToString()).hexdigest(),
                      'seed':1901,'transform':'signed cyclic permutation; weight codes +/-64, scale 2^-6'}
            (path/'feedback_manifest.json').write_text(json.dumps(manifest,indent=2))
        archive.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
        print(f'Project: {path}; input shards={len(manifest["feedback"]["inputs"])}, output shards={len(manifest["feedback"]["outputs"])}')
        if mode=='write': continue
        wall=[]
        if not args.analyze:
            start=time.perf_counter()
            model.compile() if mode=='x86' else model.build()
            wall.append(f'build wall seconds: {time.perf_counter()-start:.3f}')
            start=time.perf_counter()
            print('AIE simulator flags: '+flags,flush=True) if mode=='aie' else None
            try:
                model.build(mode+'sim',variables={'AIESIM_FLAGS':flags} if mode=='aie' else None)
            finally:
                archive_diagnostics(path,archive,mode)
            wall.append(f'simulation wall seconds: {time.perf_counter()-start:.3f}')
        for capture in (path/f'{mode}simulator_output/data').glob('*.txt'):
            archive.with_name(tag+'_'+capture.name).write_text(capture.read_text())
        diagnostics=archive_diagnostics(path,archive,mode)
        # Write diagnostics before strict capture checks, including interrupted runs.
        archive.with_suffix('.txt').write_text('\n'.join(diagnostics+wall)+'\n')
        x,y,checks,lines=analyze(path,mode,manifest)
        if args.analyze:
            lines.insert(0,f'Analysis only: {path.resolve()}; no new simulation or optimized-kernel measurement')
        lines += diagnostics
        np.savez(archive.with_suffix('.npz'),inputs=x,outputs=y)
        archive.with_suffix('.txt').write_text('\n'.join(lines+wall)+'\n')
        print('\n'.join(lines+wall))
        if not all(checks.values()): raise AssertionError('Adapter feedback validation failed')


if __name__=='__main__': main()
