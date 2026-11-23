"""Build LeWM P @ V standalone and QK -> softmax -> P @ V graphs.

The custom AIE op accepts float ONNX views of int8 QKV and uint8 Q8
probabilities. AIE4ML recovers their integer storage from the preceding DQ.
The separate standard ONNX model provides an executable ORT reference.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_value_product_onnx(
    nodes: list, initializers: list, value_infos: list, *,
    qkv_src: str, probability_src: str, dst: str, prefix: str,
    candidates: int, output_exp: int,
    qkv_exp: int | None = None, qkv_input_is_quantized: bool = False,
    probability_input_is_quantized: bool = False,
    tokens: int = 3, heads: int = 16, head_dim: int = 64,
) -> str:
    """Append custom P @ V and output QDQ; optionally DQ integer graph inputs.

    In a chain, pass the float QDQ views already produced by QKV and softmax
    without inserting redundant input DQ nodes. Standalone, set the matching
    *_input_is_quantized flags and pass int8 QKV/uint8 probability input names.
    The custom operator has no standard ONNX shape inference; its raw and
    quantized outputs need explicit `value_infos` for AIE4ML's importer.
    """
    if candidates < 1 or (tokens, heads, head_dim) != (3, 16, 64):
        raise ValueError('prototype supports C>=1, T=3, H=16, D=64')
    if not isinstance(output_exp, int):
        raise TypeError('output_exp must be a power-of-two exponent (int)')
    if qkv_input_is_quantized and not isinstance(qkv_exp, int):
        raise TypeError('quantized QKV input requires integer qkv_exp')

    if qkv_input_is_quantized:
        scale, zp, dq = (f'{prefix}_qkv_scale', f'{prefix}_qkv_zp', f'{prefix}_qkv_dq')
        initializers.extend((
            numpy_helper.from_array(np.asarray(2.0**qkv_exp, np.float32), scale),
            numpy_helper.from_array(np.array(0, np.int8), zp),
        ))
        nodes.append(helper.make_node('DequantizeLinear', [qkv_src, scale, zp], [dq], name=dq))
        qkv_src = dq
    if probability_input_is_quantized:
        scale, zp, dq = (f'{prefix}_prob_scale', f'{prefix}_prob_zp', f'{prefix}_prob_dq')
        initializers.extend((
            numpy_helper.from_array(np.asarray(2.0**-8, np.float32), scale),
            numpy_helper.from_array(np.array(0, np.uint8), zp),
        ))
        nodes.append(helper.make_node('DequantizeLinear', [probability_src, scale, zp], [dq], name=dq))
        probability_src = dq

    scale, zp = f'{prefix}_output_scale', f'{prefix}_output_zp'
    raw, q = f'{prefix}_output_float', f'{prefix}_output_q'
    shape = [candidates * tokens, heads * head_dim]
    initializers.extend((
        numpy_helper.from_array(np.asarray(2.0**output_exp, np.float32), scale),
        numpy_helper.from_array(np.array(0, np.int8), zp),
    ))
    nodes.extend((
        helper.make_node('LeWMValueProduct', [qkv_src, probability_src], [raw],
                         name=f'{prefix}_value_product', domain='lewm', candidates=candidates,
                         tokens=tokens, heads=heads, head_dim=head_dim),
        helper.make_node('QuantizeLinear', [raw, scale, zp], [q], name=f'{prefix}_quantize'),
        helper.make_node('DequantizeLinear', [q, scale, zp], [dst], name=f'{prefix}_dequantize'),
    ))
    value_infos.append(helper.make_tensor_value_info(raw, TensorProto.FLOAT, shape))
    value_infos.append(helper.make_tensor_value_info(q, TensorProto.INT8, shape))
    return dst


def _model(name: str, nodes: list, initializers: list, value_infos: list,
           inputs: list, output: tuple[str, int, list[int]], *, custom: bool) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info(n, dtype, shape) for n, dtype, shape in inputs],
        [helper.make_tensor_value_info(*output)],
        initializer=initializers, value_info=value_infos,
    )
    imports = [helper.make_operatorsetid('', 17)]
    if custom:
        imports.append(helper.make_operatorsetid('lewm', 1))
    model = helper.make_model(graph, opset_imports=imports, ir_version=9)
    onnx.checker.check_model(model)
    return model


def make_value_product_model(*, candidates: int, qkv_exp: int = -4,
                             output_exp: int = -4) -> onnx.ModelProto:
    """AIE standalone: int8 fused QKV and uint8 Q8 probability graph inputs."""
    nodes, inits, infos = [], [], []
    build_value_product_onnx(
        nodes, inits, infos, qkv_src='qkv_q', probability_src='probabilities_q',
        dst='attention', prefix='attn0_pv', candidates=candidates,
        output_exp=output_exp, qkv_exp=qkv_exp, qkv_input_is_quantized=True,
        probability_input_is_quantized=True,
    )
    return _model('lewm_value_product', nodes, inits, infos, [
        ('qkv_q', TensorProto.INT8, [3*candidates, 3072]),
        ('probabilities_q', TensorProto.UINT8, [candidates, 144]),
    ], ('attention', TensorProto.FLOAT, [3*candidates, 1024]), custom=True)


def make_qk_softmax_value_model(*, candidates: int, qkv_exp: int = -4,
                               score_exp: int = -4, output_exp: int = -4) -> onnx.ModelProto:
    """AIE chain: QKV fans out to QK and P @ V; QK -> causal softmax -> P @ V."""
    from aie4ml.onnx_ops.causal_softmax import build_causal_softmax_onnx
    from aie4ml.onnx_ops.qk_scores import build_qk_scores_onnx

    nodes, inits, infos = [], [], []
    inits.extend((
        numpy_helper.from_array(np.asarray(2.0**qkv_exp, np.float32), 'qkv_scale'),
        numpy_helper.from_array(np.array(0, np.int8), 'qkv_zp'),
    ))
    nodes.append(helper.make_node('DequantizeLinear', ['qkv_q', 'qkv_scale', 'qkv_zp'],
                                  ['qkv_dq'], name='qkv_input_dq'))
    scores = build_qk_scores_onnx(
        nodes, inits, infos, src='qkv_dq', dst='scores', prefix='attn0_qk',
        candidates=candidates, score_exp=score_exp,
    )
    probabilities = build_causal_softmax_onnx(
        nodes, inits, infos, src=scores, dst='probabilities',
        prefix='attn0_sm', candidates=candidates,
    )
    build_value_product_onnx(
        nodes, inits, infos, qkv_src='qkv_dq', probability_src=probabilities,
        dst='attention', prefix='attn0_pv', candidates=candidates, output_exp=output_exp,
    )
    return _model('lewm_qk_softmax_value', nodes, inits, infos,
                  [('qkv_q', TensorProto.INT8, [3*candidates, 3072])],
                  ('attention', TensorProto.FLOAT, [3*candidates, 1024]), custom=True)


def make_ort_reference_model(*, candidates: int, qkv_exp: int = -4,
                             output_exp: int = -4) -> onnx.ModelProto:
    """Standard ONNX reference from the SAME uint8 probability codes used by AIE."""
    inits = [
        numpy_helper.from_array(np.asarray(2.0**qkv_exp, np.float32), 'v_scale'),
        numpy_helper.from_array(np.array(0, np.int8), 'v_zp'),
        numpy_helper.from_array(np.asarray(2.0**-8, np.float32), 'p_scale'),
        numpy_helper.from_array(np.array(0, np.uint8), 'p_zp'),
        numpy_helper.from_array(np.asarray(2.0**output_exp, np.float32), 'o_scale'),
        numpy_helper.from_array(np.array(0, np.int8), 'o_zp'),
        numpy_helper.from_array(np.array([1024, 1024, 1024], np.int64), 'split_sizes'),
        numpy_helper.from_array(np.array([candidates, 16, 3, 3], np.int64), 'p_shape'),
        numpy_helper.from_array(np.array([candidates, 3, 16, 64], np.int64), 'v_shape'),
        numpy_helper.from_array(np.array([3*candidates, 1024], np.int64), 'out_shape'),
    ]
    nodes = [
        helper.make_node('DequantizeLinear', ['qkv_q', 'v_scale', 'v_zp'], ['qkv']),
        helper.make_node('DequantizeLinear', ['probabilities_q', 'p_scale', 'p_zp'], ['prob']),
        helper.make_node('Split', ['qkv', 'split_sizes'], ['q', 'k', 'v'], axis=1),
        helper.make_node('Reshape', ['v', 'v_shape'], ['v4']),
        helper.make_node('Transpose', ['v4'], ['v_heads'], perm=[0, 2, 1, 3]),
        helper.make_node('Reshape', ['prob', 'p_shape'], ['p4']),
        helper.make_node('MatMul', ['p4', 'v_heads'], ['out_heads']),
        helper.make_node('Transpose', ['out_heads'], ['out_tokens'], perm=[0, 2, 1, 3]),
        helper.make_node('Reshape', ['out_tokens', 'out_shape'], ['raw']),
        helper.make_node('QuantizeLinear', ['raw', 'o_scale', 'o_zp'], ['out_q']),
        helper.make_node('DequantizeLinear', ['out_q', 'o_scale', 'o_zp'], ['attention']),
    ]
    return _model('lewm_pv_ort', nodes, inits, [], [
        ('qkv_q', TensorProto.INT8, [3*candidates, 3072]),
        ('probabilities_q', TensorProto.UINT8, [candidates, 144]),
    ], ('attention', TensorProto.FLOAT, [3*candidates, 1024]), custom=False)