"""LeWMMaskedSoftmax builder; floating QDQ view, raw integer descriptors."""
import numpy as np
from onnx import helper, numpy_helper, TensorProto

def build_masked_softmax_onnx(nodes, initializers, infos, *, src, descriptor, prefix, bias_q=None):
    raw, code, dst = prefix+'_raw', prefix+'_q', prefix+'_out'
    scale, zero = prefix+'_scale', prefix+'_zero'
    initializers.extend([numpy_helper.from_array(np.float32(2**-8),scale),
                         numpy_helper.from_array(np.uint8(0),zero)])
    outputs=[raw]
    attrs={}
    nodes.extend([helper.make_node('LeWMMaskedSoftmax',[src, descriptor],outputs,name=prefix,domain='lewm',**attrs),
                  helper.make_node('QuantizeLinear',[raw,scale,zero],[code]),
                  helper.make_node('DequantizeLinear',[code,scale,zero],[dst])])
    infos.extend([helper.make_tensor_value_info(raw,TensorProto.FLOAT,[4,48]),
                  helper.make_tensor_value_info(dst,TensorProto.FLOAT,[4,48])])
    return dst
