"""D2: two sequential groups with shared history and live predictions."""
import numpy as np
from aie4ml.feedback import seed_schedule
from aie4ml.onnx_ops.predictor_output import prepare_parameters
from experiments.autoregression.block_reference import fixture as base_fixture
from experiments.cached_block.reference import BlockReference
from experiments.predictor_output.reference import step as head_step

SCHEDULE = [0,1,2,-1,-1,-1,2,-1,-1,-1]


def fixture(case='shared'):
    params,raw,bias,feeds=base_fixture()
    feeds['control']=np.array([[[g,c]]*4 for g,c in
        [(0,1),(0,6),(0,7),(0,0),(0,0),(0,0),(1,7),(1,0),(1,0),(1,0)]],dtype=np.int32)
    if case!='shared':
        group={'group0':0,'group1':1}[case]
        # First six calls match one group's independent history + four predictions.
        indices=[0,1]+(list(range(2,6)) if group==0 else list(range(6,10)))+[3,4,5,3]
        feeds={k:v[indices].copy() for k,v in feeds.items()}
        feeds['x_q'][2]=base_fixture()[3]['x_q'][2]
        feeds['control']=np.array([[[group,int(i==0)]]*4 for i in range(10)],dtype=np.int32)
    return params,raw,bias,feeds


def schedule_for(case):
    return SCHEDULE.copy() if case=='shared' else seed_schedule()


def sequence(params,raw,bias,feeds,case='shared',actual_inputs=None,expanded=False):
    schedule=schedule_for(case)
    if actual_inputs is not None and (actual_inputs.shape!=(10,4,192) or actual_inputs.dtype!=np.int8):
        raise ValueError('Expected ten int8 [4,192] input frames')
    engine=BlockReference(params,bias,shared_prefix=case=='shared' and not expanded)
    head=prepare_parameters(raw);xs=[];rows=[]
    for i,index in enumerate(schedule):
        x=actual_inputs[i] if actual_inputs is not None else (feeds['x_q'][index] if index>=0 else rows[-1]['prediction_output'])
        token={k:v[i].copy() for k,v in feeds.items()};token['x_q']=x
        if expanded and case=='shared':
            group,command=map(int,token['control'][0])
            if command&3==3:
                for j in range(2):
                    history={k:v[j].copy() for k,v in feeds.items()}
                    history['control']=np.array([[group,int(j==0)]]*4,dtype=np.int32)
                    engine.step(history)
            token['control']=np.array([[group,int(command==1)]]*4,dtype=np.int32)
        row=engine.step(token);row.update(head_step(row['layer_output'],head))
        xs.append(x.copy());rows.append(row)
    return np.stack(xs),{k:np.stack([r[k] for r in rows]) for k in rows[0]}


def compare(x,y,params,raw,bias,feeds,case):
    _,replay=sequence(params,raw,bias,feeds,case,actual_inputs=x)
    _,autonomous=sequence(params,raw,bias,feeds,case)
    schedule=schedule_for(case);injected=[i for i,s in enumerate(schedule) if s>=0]
    feedback=np.array([i for i,s in enumerate(schedule) if s<0],dtype=int)
    delta=np.abs(y.astype(np.int64)-replay['prediction_output'].astype(np.int64))
    drift=np.abs(y.astype(np.int64)-autonomous['prediction_output'].astype(np.int64))
    checks={'seed_inputs':all(np.array_equal(x[i],feeds['x_q'][schedule[i]]) for i in injected),
            'live_feedback':np.array_equal(x[feedback],y[feedback-1]),
            'stateful_replay_within_one_code':bool(delta.max()<=1)}
    return checks,delta,drift,replay,autonomous
