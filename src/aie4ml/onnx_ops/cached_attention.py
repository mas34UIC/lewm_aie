"""Fixed four-lane, two-group stateful attention graph (not executable by ORT)."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_cached_attention_onnx(nodes, initializers, value_infos, *, src, control,
                                bias_q, dst='attention', prefix='cached'):
    """src is an existing QDQ float view; control is raw INT32 [4,2].

    Columns of control are [group (0/1), reset-before-step (0/1)]. All four
    lanes must receive the same descriptor. Bias codes have scale 2^-11.
    """
    bias = np.asarray(bias_q)
    if bias.shape != (16, 3) or bias.dtype != np.int32:
        raise ValueError('bias_q must be int32 [16,3]')
    if np.any(np.abs(bias.astype(np.int64)) > 2**31 - 1 - 64*128*128):
        raise ValueError('bias plus QK must fit int32')
    raw, code = prefix + '_raw', prefix + '_q'
    scale, zero = prefix + '_scale', prefix + '_zero'
    initializers.extend([numpy_helper.from_array(np.float32(2**-4), scale),
                         numpy_helper.from_array(np.int8(0), zero)])
    nodes.extend([
        helper.make_node('LeWMCachedAttention', [src, control], [raw], name=prefix,
                         domain='lewm', bias_codes=bias.reshape(-1).tolist()),
        helper.make_node('QuantizeLinear', [raw, scale, zero], [code]),
        helper.make_node('DequantizeLinear', [code, scale, zero], [dst]),
    ])
    value_infos.append(helper.make_tensor_value_info(raw, TensorProto.FLOAT, [4,1024]))
    return dst


def make_cached_attention_model(bias_q, *, modular=True, shared_prefix=False):
    if shared_prefix and not modular: raise ValueError("shared prefix requires modular attention")
    nodes, initializers, infos = [], [], []
    initializers.extend([numpy_helper.from_array(np.float32(2**-4), 'qkv_scale'),
                         numpy_helper.from_array(np.int8(0), 'qkv_zero')])
    nodes.append(helper.make_node('DequantizeLinear', ['qkv_q','qkv_scale','qkv_zero'], ['qkv']))
    if modular:
        out = build_modular_cached_attention_onnx(nodes, initializers, infos, src='qkv', control='control', bias_q=bias_q, shared_prefix=shared_prefix)
    else:
        out = build_cached_attention_onnx(nodes, initializers, infos, src='qkv', control='control', bias_q=bias_q)
    graph = helper.make_graph(nodes, 'cached_attention', [
        helper.make_tensor_value_info('qkv_q', TensorProto.INT8, [4,3072]),
        helper.make_tensor_value_info('control', TensorProto.INT32, [4,2]),
    ], [helper.make_tensor_value_info(out, TensorProto.FLOAT, [4,1024])],
        initializer=initializers, value_info=infos)
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('',17),
                              helper.make_operatorsetid('lewm',1)], ir_version=9)
    onnx.checker.check_model(model)
    return model


def build_modular_cached_attention_onnx(nodes, initializers, infos, *, src, control, bias_q, prefix="", shared_prefix=False):
    """Compose three modules from an existing QDQ view and raw control."""
    from .cached_qk import build_cached_qk_onnx
    from .masked_softmax import build_masked_softmax_onnx
    from .cached_value_product import build_cached_value_product_onnx
    scores, descriptor = build_cached_qk_onnx(nodes, initializers, infos, src=src, control=control, bias_q=bias_q, prefix=prefix+'cached_qk', shared_prefix=shared_prefix)
    probabilities = build_masked_softmax_onnx(nodes, initializers, infos, src=scores, descriptor=descriptor, prefix=prefix+'masked_softmax')
    out = build_cached_value_product_onnx(nodes, initializers, infos, src=src, probabilities=probabilities, descriptor=descriptor, prefix=prefix+'cached_value_product', shared_prefix=shared_prefix)
    return out
