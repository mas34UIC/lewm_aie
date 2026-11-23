"""Standalone and chained LeWM causal softmax graphs and an ORT reference."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_causal_softmax_onnx(
    nodes: list, initializers: list, value_infos: list, *,
    src: str, dst: str, prefix: str, candidates: int,
    score_exp: int | None = None, input_is_quantized: bool = False,
    tokens: int = 3, heads: int = 16,
) -> str:
    """Append custom causal softmax and uint8 QDQ; optionally DQ an int8 graph input.

    With input_is_quantized=False, src is already the QK Q/DQ float view, so
    inserting another DQ would lose its existing quantization intent.
    """
    if candidates < 1 or (tokens, heads) != (3, 16):
        raise ValueError('prototype supports C>=1, T=3, H=16')
    if input_is_quantized and not isinstance(score_exp, int):
        raise TypeError('quantized score input requires integer score_exp')
    shape = [candidates, heads * tokens * tokens]
    probability_scale = f'{prefix}_probability_scale'
    probability_zero = f'{prefix}_probability_zero'
    raw = f'{prefix}_probability_float'
    quantized = f'{prefix}_probability_q'
    initializers.extend((
        numpy_helper.from_array(np.asarray(2.0**-8, np.float32), probability_scale),
        numpy_helper.from_array(np.array(0, np.uint8), probability_zero),
    ))
    if input_is_quantized:
        scale, zero, dq = f'{prefix}_score_scale', f'{prefix}_score_zero', f'{prefix}_score_dq'
        initializers.extend((
            numpy_helper.from_array(np.asarray(2.0**score_exp, np.float32), scale),
            numpy_helper.from_array(np.array(0, np.int8), zero),
        ))
        nodes.append(helper.make_node('DequantizeLinear', [src, scale, zero], [dq], name=dq))
        src = dq
    nodes.extend((
        helper.make_node('LeWMCausalSoftmax', [src], [raw],
                         name=f'{prefix}_causal_softmax', domain='lewm',
                         candidates=candidates, tokens=tokens, heads=heads),
        helper.make_node('QuantizeLinear', [raw, probability_scale, probability_zero],
                         [quantized], name=f'{prefix}_quantize'),
        helper.make_node('DequantizeLinear', [quantized, probability_scale, probability_zero],
                         [dst], name=f'{prefix}_dequantize'),
    ))
    value_infos.append(helper.make_tensor_value_info(raw, TensorProto.FLOAT, shape))
    value_infos.append(helper.make_tensor_value_info(quantized, TensorProto.UINT8, shape))
    return dst


def make_causal_softmax_model(*, candidates: int, score_exp: int = -4,
                              src: str = 'scores_q', dst: str = 'probabilities') -> onnx.ModelProto:
    """Small AIE compilation target; ORT cannot run the custom lewm op."""
    nodes, initializers, value_infos = [], [], []
    build_causal_softmax_onnx(
        nodes, initializers, value_infos, src=src, dst=dst,
        prefix='attn0_sm', candidates=candidates, score_exp=score_exp,
        input_is_quantized=True,
    )
    graph = helper.make_graph(
        nodes, 'lewm_causal_softmax',
        [helper.make_tensor_value_info(src, TensorProto.INT8, [candidates, 144])],
        [helper.make_tensor_value_info(dst, TensorProto.FLOAT, [candidates, 144])],
        initializer=initializers, value_info=value_infos,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', 17),
                                                    helper.make_operatorsetid('lewm', 1)], ir_version=9)
    onnx.checker.check_model(model)
    return model


def make_ort_reference_model(*, candidates: int, score_exp: int = -4) -> onnx.ModelProto:
    """DQ -> causal Where(-inf) -> Softmax(axis=-1) -> uint8 QDQ."""
    initializers = [
        numpy_helper.from_array(np.asarray(2.0**score_exp, np.float32), 'score_scale'),
        numpy_helper.from_array(np.array(0, np.int8), 'score_zero'),
        numpy_helper.from_array(np.asarray(2.0**-8, np.float32), 'probability_scale'),
        numpy_helper.from_array(np.array(0, np.uint8), 'probability_zero'),
        numpy_helper.from_array(np.array([candidates, 16, 3, 3], np.int64), 'scores_shape'),
        numpy_helper.from_array(np.array([candidates, 144], np.int64), 'flat_shape'),
        numpy_helper.from_array(np.tri(3, 3, dtype=np.bool_).reshape(1, 1, 3, 3), 'causal_mask'),
        numpy_helper.from_array(np.asarray(-np.inf, np.float32), 'minus_inf'),
    ]
    nodes = [
        helper.make_node('DequantizeLinear', ['scores_q', 'score_scale', 'score_zero'], ['scores_float']),
        helper.make_node('Reshape', ['scores_float', 'scores_shape'], ['scores_4d']),
        helper.make_node('Where', ['causal_mask', 'scores_4d', 'minus_inf'], ['masked']),
        helper.make_node('Softmax', ['masked'], ['probabilities_4d'], axis=-1),
        helper.make_node('Reshape', ['probabilities_4d', 'flat_shape'], ['probabilities_flat']),
        helper.make_node('QuantizeLinear', ['probabilities_flat', 'probability_scale', 'probability_zero'],
                         ['probabilities_q']),
        helper.make_node('DequantizeLinear', ['probabilities_q', 'probability_scale', 'probability_zero'],
                         ['probabilities']),
    ]
    graph = helper.make_graph(
        nodes, 'lewm_causal_softmax_ort',
        [helper.make_tensor_value_info('scores_q', TensorProto.INT8, [candidates, 144])],
        [helper.make_tensor_value_info('probabilities', TensorProto.FLOAT, [candidates, 144])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model


def make_qk_causal_softmax_model(*, candidates: int, qkv_exp: int = -4,
                                 score_exp: int = -4) -> onnx.ModelProto:
    """AIE-only chain; QK QDQ directly supplies the causal softmax input."""
    from aie4ml.onnx_ops.qk_scores import build_qk_scores_onnx

    nodes, initializers, value_infos = [], [], []
    qk_out = build_qk_scores_onnx(
        nodes, initializers, value_infos, src='qkv_q', dst='qk_scores',
        prefix='attn0_qk', candidates=candidates, score_exp=score_exp,
        qkv_exp=qkv_exp, input_is_quantized=True,
    )
    sm_out = build_causal_softmax_onnx(
        nodes, initializers, value_infos, src=qk_out, dst='probabilities',
        prefix='attn0_sm', candidates=candidates,
    )
    graph = helper.make_graph(
        nodes, 'lewm_qk_causal_softmax',
        [helper.make_tensor_value_info('qkv_q', TensorProto.INT8, [3 * candidates, 3072])],
        [helper.make_tensor_value_info(sm_out, TensorProto.FLOAT, [candidates, 144])],
        initializer=initializers, value_info=value_infos,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', 17),
                                                    helper.make_operatorsetid('lewm', 1)], ir_version=9)
    onnx.checker.check_model(model)
    return model