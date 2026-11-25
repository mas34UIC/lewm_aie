"""Output-head fixture, mathematical affine LN, and integer MLP reference."""
import numpy as np
from aie4ml.onnx_ops.predictor_output import validate, LN_EPS, BN_EPS
from experiments.cached_block.reference import dense, clip


def fixture(seed=884):
    r=np.random.default_rng(seed)
    return dict(ln_gamma=r.uniform(.75,1.25,192),ln_beta=r.normal(0,.03,192),
        fc1_weight=r.normal(0,.015,(2048,192)),fc1_bias=r.normal(0,.02,2048),
        bn_gamma=r.uniform(-1.2,1.2,2048),bn_beta=r.normal(0,.03,2048),
        bn_mean=r.normal(0,.05,2048),bn_var=r.uniform(.5,1.5,2048),
        fc2_weight=r.normal(0,.015,(192,2048)),fc2_bias=r.normal(0,.02,192))


def load_fixture(path):
    with np.load(path,allow_pickle=False) as data: return validate(dict(data))


def float_mlp(x,f):
    y=x@f['fc1_weight'].T+f['fc1_bias']
    y=(y-f['bn_mean'])/np.sqrt(f['bn_var']+BN_EPS)*f['bn_gamma']+f['bn_beta']
    return np.maximum(y,0)@f['fc2_weight'].T+f['fc2_bias']


def mlp_from_norm(x,params):
    hidden=dense(x,params.fc1,relu=True)
    return {'prediction_hidden':hidden,'prediction_output':dense(hidden,params.fc2)}


def step(x,params):
    v=x.astype(np.float64)/16
    c=v-v.mean(axis=-1,keepdims=True)
    y=c/np.sqrt(np.mean(c*c,axis=-1,keepdims=True)+LN_EPS)
    norm=clip(np.rint((y*params.gamma+params.beta)*16))
    return {'final_norm':norm,**mlp_from_norm(norm,params)}


def sequence(x,params):
    rows=[step(frame,params) for frame in x]
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def inputs(seed=885):
    r=np.random.default_rng(seed)
    x=r.integers(-32,33,(10,4,192),dtype=np.int8)
    x[0,0]=0;x[0,1]=31;x[0,2]=-31
    x[1,0,::2]=127;x[1,0,1::2]=-128
    return x
