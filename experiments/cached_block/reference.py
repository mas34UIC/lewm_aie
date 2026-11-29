"""Sequential integer block oracle; LayerNorm is a mathematical approximation."""
import numpy as np
from aie4ml.onnx_ops.conditional_block import DenseParams, EPS, EXPS
from experiments.kv_cache.reference import CachedAttention, window_reference, round_shift
from experiments.kv_cache.test_cached_attention import stimulus as cache_stimulus, validate_controls
ITERS=10


def clip(x): return np.clip(x,-128,127).astype(np.int8)


def requant(x,shift):
    return clip(round_shift(x,shift) if shift>=0 else np.asarray(x,dtype=np.int64)*(1<<-shift))


def dense(x,p,relu=False):
    acc=x.astype(np.int64)@p.weight.astype(np.int64).T
    if p.bias is not None:
        b=np.rint(p.bias.astype(np.float64)/2.0**(-4+p.weight_exp))
        if np.any(np.abs(b)>np.iinfo(np.int32).max): raise ValueError('bias out of range')
        acc+=b.astype(np.int64)
    if relu: acc=np.maximum(acc,0)
    return requant(acc,-p.weight_exp)


def affine(x,g,b,gexp,bexp):
    common=min(-4+gexp,bexp)
    acc=x.astype(np.int64)*g.astype(np.int64)*(1<<(-4+gexp-common))
    acc+=b.astype(np.int64)*(1<<(bexp-common))
    return requant(acc,-4-common)


def layernorm(x):
    x=x.astype(np.float64)/16
    centered=x-x.mean(axis=-1,keepdims=True)
    return clip(np.rint(centered/np.sqrt(np.mean(centered**2,axis=-1,keepdims=True)+EPS)*16))


def parameters(seed=731):
    rng=np.random.default_rng(seed)
    return {name:DenseParams(rng.integers(-2,3,shape,dtype=np.int8),-7,
                None if name=='qkv' else rng.normal(0,.01,shape[0]).astype(np.float32))
            for name,shape in {'qkv':(3072,192),'out':(192,1024),'fc1':(2048,192),'fc2':(192,2048)}.items()}


def stimulus(workload='performance',seed=731):
    bias,cache_feeds,_=cache_stimulus(workload)
    rng=np.random.default_rng(seed+1)
    feeds={'control':cache_feeds['control'],'x_q':clip(np.rint(rng.normal(0,.7,(ITERS,4,192))*16))}
    for branch in ('msa','mlp'):
        for role,mean,std in [('gain',1,.18),('shift',0,.08),('gate',.3,.18)]:
            feeds[f'{role}_{branch}_q']=clip(np.rint(rng.normal(mean,std,(ITERS,4,192))/2.0**EXPS[role]))
    # Entire rows bypass each branch independently, including one complete identity step.
    feeds['gate_msa_q'][4,0]=0
    feeds['gate_mlp_q'][4,0]=0
    validate_controls(feeds['control'])
    return bias,feeds


class BlockReference:
    def __init__(self,params,bias,entry='block', *, shared_prefix=False):
        self.params=params; self.bias=bias; self.entry=entry
        self.cache=CachedAttention(bias,groups=2); self.history={}
        self.shared_prefix=shared_prefix
        self.prefix_history=None
        if shared_prefix:
            from experiments.shared_prefix.reference import SharedPrefixAttention
            self.cache=SharedPrefixAttention(bias,groups=2)
        self.attention_trace=None

    def step(self,inputs):
        control=np.asarray(inputs['control'])
        if control.shape!=(4,2) or control.dtype!=np.int32 or not np.all(control==control[:1]):
            raise ValueError('control must be identical int32 [4,2] lanes')
        group,word=map(int,control[0]);op=word&3;version=word>>2
        if group not in (0,1) or word<0 or (word>1 and
            (not self.shared_prefix or op not in (2,3) or version==0)):
            raise ValueError('invalid block cache command')
        if word==1:
            self.cache.reset(group);self.history[group]=[]
        if op==3:
            self.cache.restore_prefix(group,version)
            self.history[group]=[x.copy() for x in self.prefix_history]
        x0=inputs['x_q'];x=x0;out={}
        if self.entry=='block':
            out['norm1']=x=layernorm(x)
            out['mod_msa']=x=affine(x,inputs['gain_msa_q'],inputs['shift_msa_q'],-5,-5)
        out['qkv']=x=dense(x,self.params['qkv']);out['qkv_repacked']=x.copy()
        self.history[group].append(x.copy())
        self.attention_trace=self.cache.step(x,group=group)
        if op==2:
            self.cache.save_prefix(group,version)
            self.prefix_history=[v.copy() for v in self.history[group]]
        oracle=window_reference(np.stack(self.history[group],axis=1),self.bias)[-1]
        for field in ('values','scores','probabilities'):
            np.testing.assert_array_equal(getattr(self.attention_trace,field),getattr(oracle,field))
        out['scores']=self.attention_trace.scores.copy()
        out['probabilities']=self.attention_trace.probabilities.copy()
        out['attention_values']=x=self.attention_trace.values
        out['attention_projection']=x=dense(x,self.params['out'])
        if self.entry=='projection': return out
        out['post_attention']=x1=affine(x,inputs['gate_msa_q'],x0,-6,-4)
        out['norm2']=x=layernorm(x1)
        out['mod_mlp']=x=affine(x,inputs['gain_mlp_q'],inputs['shift_mlp_q'],-5,-5)
        out['mlp_hidden']=x=dense(x,self.params['fc1'],relu=True)
        out['mlp_projection']=x=dense(x,self.params['fc2'])
        out['layer_output']=affine(x,inputs['gate_mlp_q'],x1,-6,-4)
        return out


def sequence(feeds,params,bias,entry='block', *, shared_prefix=False):
    if not shared_prefix: validate_controls(feeds['control'])
    engine=BlockReference(params,bias,entry,shared_prefix=shared_prefix)
    rows=[engine.step({name:value[i] for name,value in feeds.items()}) for i in range(ITERS)]
    return {name:np.stack([r[name] for r in rows]) for name in rows[0]}
