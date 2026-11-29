"""LeWMCachedValueProduct builder; floating QDQ view, raw integer descriptors."""
import numpy as np
from onnx import helper, numpy_helper, TensorProto

def build_cached_value_product_onnx(nodes, initializers, infos, *, src, probabilities, descriptor, prefix, bias_q=None, shared_prefix=False):
    raw, code, dst = prefix+'_raw', prefix+'_q', prefix+'_out'
    scale, zero = prefix+'_scale', prefix+'_zero'
    initializers.extend([numpy_helper.from_array(np.float32(2**-4),scale),
                         numpy_helper.from_array(np.int8(0),zero)])
    outputs=[raw]
    attrs={'shared_prefix':int(shared_prefix)}
    nodes.extend([helper.make_node('LeWMCachedValueProduct',[src, probabilities, descriptor],outputs,name=prefix,domain='lewm',**attrs),
                  helper.make_node('QuantizeLinear',[raw,scale,zero],[code]),
                  helper.make_node('DequantizeLinear',[code,scale,zero],[dst])])
    infos.extend([helper.make_tensor_value_info(raw,TensorProto.FLOAT,[4,1024]),
                  helper.make_tensor_value_info(dst,TensorProto.FLOAT,[4,1024])])
    return dst
