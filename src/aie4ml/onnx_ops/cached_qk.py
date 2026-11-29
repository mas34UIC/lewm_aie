"""LeWMCachedQK builder; floating QDQ view, raw integer descriptors."""
import numpy as np
from onnx import helper, numpy_helper, TensorProto

def build_cached_qk_onnx(nodes, initializers, infos, *, src, control, prefix, bias_q=None, shared_prefix=False):
    raw, code, dst = prefix+'_raw', prefix+'_q', prefix+'_out'
    scale, zero = prefix+'_scale', prefix+'_zero'
    initializers.extend([numpy_helper.from_array(np.float32(2**-4),scale),
                         numpy_helper.from_array(np.int8(0),zero)])
    outputs=[raw]
    attrs={'shared_prefix':int(shared_prefix)}
    from .cached_attention import build_cached_attention_onnx
    # Reuse existing bias validation without emitting the fused operation.
    build_cached_attention_onnx([], [], [], src=src, control=control, bias_q=bias_q)
    descriptor=prefix+'_descriptor'
    outputs.append(descriptor)
    infos.append(helper.make_tensor_value_info(descriptor,TensorProto.INT32,[4,4]))
    attrs['bias_codes']=np.asarray(bias_q).reshape(-1).tolist()
    nodes.extend([helper.make_node('LeWMCachedQK',[src, control],outputs,name=prefix,domain='lewm',**attrs),
                  helper.make_node('QuantizeLinear',[raw,scale,zero],[code]),
                  helper.make_node('DequantizeLinear',[code,scale,zero],[dst])])
    infos.extend([helper.make_tensor_value_info(raw,TensorProto.FLOAT,[4,48]),
                  helper.make_tensor_value_info(dst,TensorProto.FLOAT,[4,48])])
    return (dst, descriptor)
