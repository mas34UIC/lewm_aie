"""Four-row cached conditional-block composition; no simulator dependencies."""
from dataclasses import dataclass
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from .cached_attention import build_modular_cached_attention_onnx
from .qkv_repack import build_qkv_repack_onnx
D=192
EPS=2.0**-8
EXPS={'x':-4,'gain':-5,'shift':-5,'gate':-6,'ln':-4,'mod':-4,'qkv':-4,'pv':-4,
      'projection':-4,'residual':-4,'mlp_hidden':-4,'mlp_projection':-4}
BOUNDARIES=('norm1','mod_msa','qkv','qkv_repacked','attention_values','attention_projection',
            'post_attention','norm2','mod_mlp','mlp_hidden','mlp_projection','layer_output')
WIDTHS={b:3072 if b in ('qkv','qkv_repacked') else 1024 if b=='attention_values' else 2048 if b=='mlp_hidden' else 192 for b in BOUNDARIES}
@dataclass
class DenseParams:
    weight: np.ndarray
    weight_exp: int
    bias: np.ndarray | None
@dataclass
class GraphParts:
    nodes: list
    initializers: list
    value_infos: list
def add_initializer(parts: GraphParts, array, name: str) -> str:
    parts.initializers.append(numpy_helper.from_array(np.asarray(array), name))
    return name


def add_dq(parts: GraphParts, src: str, exp: int, prefix: str, *,
           unsigned: bool = False, zero_dtype=None) -> str:
    scale = add_initializer(parts, np.asarray(2.0**exp, np.float32), f'{prefix}_scale')
    zp = add_initializer(parts, np.array(0, zero_dtype or (np.uint8 if unsigned else np.int8)),
                         f'{prefix}_zp')
    dst = f'{prefix}_dq'
    parts.nodes.append(helper.make_node('DequantizeLinear', [src, scale, zp], [dst], name=dst))
    return dst


def add_qdq(parts: GraphParts, src: str, exp: int, prefix: str, *, unsigned: bool = False) -> str:
    scale = add_initializer(parts, np.asarray(2.0**exp, np.float32), f'{prefix}_scale')
    dtype = np.uint8 if unsigned else np.int8
    zp = add_initializer(parts, np.array(0, dtype), f'{prefix}_zp')
    code, dst = f'{prefix}_q', f'{prefix}_dq'
    parts.nodes.extend((
        helper.make_node('QuantizeLinear', [src, scale, zp], [code], name=f'{prefix}_quantize'),
        helper.make_node('DequantizeLinear', [code, scale, zp], [dst], name=f'{prefix}_dequantize'),
    ))
    return dst


def add_ln(parts: GraphParts, x: str, prefix: str) -> str:
    gamma = add_initializer(parts, np.ones(D, np.float32), f'{prefix}_gamma')
    beta = add_initializer(parts, np.zeros(D, np.float32), f'{prefix}_beta')
    raw = f'{prefix}_raw'
    parts.nodes.append(helper.make_node('LayerNormalization', [x, gamma, beta], [raw],
                                        name=prefix, epsilon=EPS))
    return add_qdq(parts, raw, EXPS['ln'], f'{prefix}_output')


def add_affine(parts: GraphParts, x: str, gain: str, bias: str, exp: int, prefix: str) -> str:
    """One Mul+Add pair recognized as the fused dynamic_affine in AIE4ML.

    X, G, B are already float ONNX views of quantized runtime tensors.
    There is deliberately no QDQ between multiplication and addition.
    """
    product, raw = f'{prefix}_product', f'{prefix}_raw'
    parts.nodes.extend((
        helper.make_node('Mul', [x, gain], [product], name=f'dynamic_affine_mul_{prefix}'),
        helper.make_node('Add', [product, bias], [raw], name=f'dynamic_affine_add_{prefix}'),
    ))
    return add_qdq(parts, raw, exp, f'{prefix}_output')


def add_dense(parts: GraphParts, x: str, params: DenseParams, prefix: str,
              exp: int, *, x_exp: int, relu: bool = False) -> str:
    w_name = add_initializer(parts, np.ascontiguousarray(params.weight.T), f'{prefix}_w_q')
    w = add_dq(parts, w_name, params.weight_exp, f'{prefix}_w')
    raw = f'{prefix}_raw'
    if params.bias is None:
        parts.nodes.append(helper.make_node('MatMul', [x, w], [raw], name=prefix))
    else:
        # The int32 bias lives in the dense accumulator, whose scale is the
        # product of the int8 input and weight scales. Expose that intent with
        # a constant int32 -> DQ, while Gemm remains float in standard ONNX.
        b_exp = x_exp + params.weight_exp
        scale = np.float32(2.0**b_exp)
        codes = np.rint(params.bias.astype(np.float64) / float(scale))
        if np.any(codes < np.iinfo(np.int32).min) or np.any(codes > np.iinfo(np.int32).max):
            raise ValueError(f'{prefix}: bias is outside the signed int32 accumulator range.')
        b_q = add_initializer(parts, codes.astype(np.int32), f'{prefix}_bias_q')
        b = add_dq(parts, b_q, b_exp, f'{prefix}_bias', zero_dtype=np.int32)
        parts.nodes.append(helper.make_node('Gemm', [x, w, b], [raw], name=prefix))
    if relu:
        activated = f'{prefix}_relu'
        parts.nodes.append(helper.make_node('Relu', [raw], [activated], name=activated))
        raw = activated
    return add_qdq(parts, raw, exp, f'{prefix}_output')



def build_cached_block_parts(params, bias_q, *, entry='block', boundary='layer_output', shared_prefix=False):
    if entry not in ('block','projection') or boundary not in BOUNDARIES:
        raise ValueError('unknown entry/boundary')
    if entry=='projection' and boundary not in BOUNDARIES[2:6]:
        raise ValueError('projection entry ends at attention_projection')
    parts=GraphParts([],[],[])
    inputs=[]
    def input_view(name,exp):
        inputs.append(helper.make_tensor_value_info(name,TensorProto.INT8,[4,D]))
        return add_dq(parts,name,exp,name)
    x0=input_view('x_q',-4)
    def cond(role,branch): return input_view(f'{role}_{branch}_q',EXPS[role])
    def finish(value):
        return parts, inputs, value, WIDTHS[boundary]
    x=x0
    if entry=='block':
        x=add_ln(parts,x,'norm1')
        if boundary=='norm1': return finish(x)
        x=add_affine(parts,x,cond('gain','msa'),cond('shift','msa'),-4,'mod_msa')
        if boundary=='mod_msa': return finish(x)
    x=add_dense(parts,x,params['qkv'],'qkv',-4,x_exp=-4)
    if boundary=='qkv': return finish(x)
    x=build_qkv_repack_onnx(parts.nodes,parts.value_infos,src=x,dst='qkv_repacked',prefix='qkv',candidates=4,tokens=1)
    if boundary=='qkv_repacked': return finish(x)
    inputs.append(helper.make_tensor_value_info('control',TensorProto.INT32,[4,2]))
    x=build_modular_cached_attention_onnx(parts.nodes,parts.initializers,parts.value_infos,src=x,control='control',bias_q=bias_q,shared_prefix=shared_prefix)
    if boundary=='attention_values': return finish(x)
    x=add_dense(parts,x,params['out'],'output_projection',-4,x_exp=-4)
    if boundary=='attention_projection': return finish(x)
    x1=add_affine(parts,x,cond('gate','msa'),x0,-4,'residual_msa')
    if boundary=='post_attention': return finish(x1)
    x=add_ln(parts,x1,'norm2')
    if boundary=='norm2': return finish(x)
    x=add_affine(parts,x,cond('gain','mlp'),cond('shift','mlp'),-4,'mod_mlp')
    if boundary=='mod_mlp': return finish(x)
    x=add_dense(parts,x,params['fc1'],'mlp_fc1',-4,x_exp=-4,relu=True)
    if boundary=='mlp_hidden': return finish(x)
    x=add_dense(parts,x,params['fc2'],'mlp_fc2',-4,x_exp=-4)
    if boundary=='mlp_projection': return finish(x)
    return finish(add_affine(parts,x,cond('gate','mlp'),x1,-4,'residual_mlp'))


def build_cached_block_model(params, bias_q, *, entry='block', boundary='layer_output', shared_prefix=False):
    parts,inputs,value,width=build_cached_block_parts(params,bias_q,entry=entry,boundary=boundary,shared_prefix=shared_prefix)
    graph=helper.make_graph(parts.nodes,'cached_block',inputs,
        [helper.make_tensor_value_info(value,TensorProto.FLOAT,[4,width])],
        initializer=parts.initializers,value_info=parts.value_infos)
    model=helper.make_model(graph,opset_imports=[helper.make_operatorsetid('',17),helper.make_operatorsetid('lewm',1)],ir_version=9)
    onnx.checker.check_model(model)
    return model
