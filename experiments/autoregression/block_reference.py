"""One cached predictor rollout. LN remains a mathematical reference."""
import numpy as np
from aie4ml.onnx_ops.conditional_block import DenseParams
from aie4ml.onnx_ops.predictor_output import prepare_parameters
from experiments.cached_block.reference import BlockReference, parameters, stimulus
from experiments.predictor_output.reference import fixture as head_fixture, step as head_step
from experiments.kv_cache.test_cached_attention import validate_controls

ITERS=10
ACTION_SCHEDULE=['past_action_0','past_action_1']+[f'candidate_action_{i}' for i in range(8)]


def fixture():
    bias, feeds=stimulus('performance')
    # History is common across the four candidates; candidate actions start at call3.
    feeds['x_q'][:3]=feeds['x_q'][:3,:1]
    for name in feeds:
        if name not in ('x_q','control'): feeds[name][:2]=feeds[name][:2,:1]
    feeds['x_q'][3:]=101  # Never connected to the predictor input PLIO.
    return parameters(),head_fixture(),bias,feeds


def save_fixture(path, params, raw, bias, feeds):
    arrays={f'feed_{k}':v for k,v in feeds.items()}
    arrays.update({f'head_{k}':v for k,v in raw.items()}); arrays['bias']=bias
    for name,p in params.items():
        arrays[f'block_{name}_weight']=p.weight
        arrays[f'block_{name}_exp']=np.array(p.weight_exp)
        if p.bias is not None: arrays[f'block_{name}_bias']=p.bias
    np.savez(path,**arrays)


def load_fixture(path):
    with np.load(path,allow_pickle=False) as saved:
        d=dict(saved)
    params={name:DenseParams(d[f'block_{name}_weight'],int(d[f'block_{name}_exp']),d.get(f'block_{name}_bias'))
            for name in ('qkv','out','fc1','fc2')}
    return params,{k[5:]:v for k,v in d.items() if k.startswith('head_')},d['bias'],{k[5:]:v for k,v in d.items() if k.startswith('feed_')}


def sequence(params, raw, bias, feeds, actual_inputs=None):
    validate_controls(feeds['control'])
    if actual_inputs is not None and (actual_inputs.shape!=(10,4,192) or actual_inputs.dtype!=np.int8):
        raise ValueError('Replay requires ten [4,192] signed int8 inputs')
    engine=BlockReference(params,bias); head=prepare_parameters(raw)
    xs=[];rows=[]
    for i in range(ITERS):
        x=(actual_inputs[i] if actual_inputs is not None else feeds['x_q'][i] if i<3 else rows[-1]['prediction_output'])
        inputs={name:values[i] for name,values in feeds.items()};inputs['x_q']=x
        row=engine.step(inputs);row.update(head_step(row['layer_output'],head))
        xs.append(x.copy());rows.append(row)
    return np.stack(xs),{name:np.stack([r[name] for r in rows]) for name in rows[0]}


def compare(actual_x, actual_y, params, raw, bias, feeds):
    _,autonomous=sequence(params,raw,bias,feeds)
    _,replay=sequence(params,raw,bias,feeds,actual_inputs=actual_x)
    replay_delta=np.abs(actual_y.astype(np.int64)-replay['prediction_output'].astype(np.int64))
    drift=np.abs(actual_y.astype(np.int64)-autonomous['prediction_output'].astype(np.int64))
    checks={'seed_inputs':np.array_equal(actual_x[:3],feeds['x_q'][:3]),
            'live_feedback':np.array_equal(actual_x[3:],actual_y[2:-1]),
            'stateful_replay_within_one_code':bool(replay_delta.max()<=1)}
    return checks,replay_delta,drift,replay,autonomous
