"""Final affine LayerNorm and evaluation-BatchNorm-folded prediction MLP."""
from dataclasses import dataclass
import math
import numpy as np
import onnx
from onnx import helper, TensorProto
from .conditional_block import (DenseParams, GraphParts, add_initializer, add_dq,
    add_qdq, add_dense, build_cached_block_parts)

LN_EPS=2.0**-8
BN_EPS=1e-5
BOUNDARIES=('final_norm','prediction_hidden','prediction_output')
SHAPES={'ln_gamma':(192,), 'ln_beta':(192,), 'fc1_weight':(2048,192),
        'fc1_bias':(2048,), 'bn_gamma':(2048,), 'bn_beta':(2048,),
        'bn_mean':(2048,), 'bn_var':(2048,), 'fc2_weight':(192,2048), 'fc2_bias':(192,)}

@dataclass
class OutputParams:
    gamma: np.ndarray
    beta: np.ndarray
    fc1: DenseParams
    fc2: DenseParams
    metadata: dict


def validate(fixture):
    if set(fixture)!=set(SHAPES): raise ValueError(f'expected parameter keys {sorted(SHAPES)}')
    result={}
    for name,shape in SHAPES.items():
        a=np.asarray(fixture[name],dtype=np.float64)
        if a.shape!=shape or not np.all(np.isfinite(a)): raise ValueError(f'{name}: expected finite {shape}')
        result[name]=a.copy()
    if np.any(result['bn_var']<0): raise ValueError('negative running variance')
    return result


def fold_batchnorm(fixture):
    f=validate(fixture)
    a=f['bn_gamma']/np.sqrt(f['bn_var']+BN_EPS)
    return a[:,None]*f['fc1_weight'],a*(f['fc1_bias']-f['bn_mean'])+f['bn_beta']


def quantize_dense(weight,bias):
    if not np.all(np.isfinite(weight)) or not np.all(np.isfinite(bias)):
        raise ValueError('nonfinite folded parameters')
    maximum=float(np.max(np.abs(weight)))
    exp=0 if maximum==0 else math.ceil(math.log2(maximum/127))
    # With int8 2^-4 on both sides, output shift is -weight_exp.
    if not -30<=exp<=0: raise ValueError(f'unsupported dense shift {-exp}')
    q=np.rint(weight/2.0**exp)
    if np.any(np.abs(q)>127): raise ValueError('weight quantization overflow')
    b=np.rint(bias/2.0**(-4+exp))
    if not np.all(np.isfinite(b)) or np.any(b<-(2**31)) or np.any(b>2**31-1): raise ValueError('bias overflow')
    # Conservative int32 accumulation bound for any int8 input.
    if np.any(np.sum(np.abs(q),axis=1)*128+np.abs(b)>2**31-1): raise ValueError('accumulator overflow')
    return DenseParams(q.astype(np.int8),exp,bias.astype(np.float64))


def prepare_parameters(fixture):
    f=validate(fixture);w,b=fold_batchnorm(f)
    first=quantize_dense(w,b);second=quantize_dense(f['fc2_weight'],f['fc2_bias'])
    return OutputParams(f['ln_gamma'].astype(np.float32),f['ln_beta'].astype(np.float32),first,second,
        {'ln_epsilon':LN_EPS,'bn_epsilon':BN_EPS,'bn_folded_before_quantization':True,
         'activation':'ReLU','fc1_weight_exp':first.weight_exp,'fc2_weight_exp':second.weight_exp,
         'activation_exp':-4})


def build_predictor_output_onnx(parts,src,params,*,boundary='prediction_output',prefix='predictor_output'):
    if boundary not in BOUNDARIES: raise ValueError('unknown output boundary')
    gamma=add_initializer(parts,params.gamma,prefix+'_gamma')
    beta=add_initializer(parts,params.beta,prefix+'_beta')
    raw=prefix+'_norm_raw'
    parts.nodes.append(helper.make_node('LayerNormalization',[src,gamma,beta],[raw],name=prefix+'_norm',epsilon=LN_EPS))
    x=add_qdq(parts,raw,-4,prefix+'_norm_output')
    if boundary=='final_norm': return x
    x=add_dense(parts,x,params.fc1,prefix+'_fc1',-4,x_exp=-4,relu=True)
    if boundary=='prediction_hidden': return x
    return add_dense(parts,x,params.fc2,prefix+'_fc2',-4,x_exp=-4)


def make_predictor_output_model(params,*,boundary='prediction_output',block_params=None,bias_q=None,shared_prefix=False):
    if shared_prefix and block_params is None:
        raise ValueError('shared prefix requires an integrated cached block')
    if block_params is None:
        parts=GraphParts([],[],[])
        inputs=[helper.make_tensor_value_info('x_q',TensorProto.INT8,[4,192])]
        src=add_dq(parts,'x_q',-4,'head_input')
    else:
        parts,inputs,src,_=build_cached_block_parts(block_params,bias_q,shared_prefix=shared_prefix)
    out=build_predictor_output_onnx(parts,src,params,boundary=boundary)
    width=2048 if boundary=='prediction_hidden' else 192
    graph=helper.make_graph(parts.nodes,'predictor_output',inputs,
        [helper.make_tensor_value_info(out,TensorProto.FLOAT,[4,width])],initializer=parts.initializers,value_info=parts.value_infos)
    model=helper.make_model(graph,opset_imports=[helper.make_operatorsetid('',17),helper.make_operatorsetid('lewm',1)],ir_version=9)
    onnx.checker.check_model(model)
    return model
