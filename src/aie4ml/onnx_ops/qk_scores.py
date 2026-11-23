"""Standalone LeWM QK-score graphs: an AIE-only op and an ORT reference.

The AIE input is the actual int8 fused QKV tensor [3*C, 3072]. Its QDQ
meaning is identical to the existing QKV projection's output boundary.
For the first kernel the score output is [C, 144], flattened [head, query,
key] per candidate. Reshape to [C, 16, 3, 3] in the test.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_qk_scores_onnx(
    nodes: list, initializers: list, value_infos: list, *, src: str, dst: str,
    prefix: str, candidates: int, score_exp: int, qkv_exp: int | None = None,
    input_is_quantized: bool = False,
    tokens: int = 3, heads: int = 16, head_dim: int = 64,
) -> str:
    """Append lewm::LeWMQKScores -> score QDQ, with optional input DQ.

    Integrated path: `src` is the existing QKV projection's float ONNX
    QDQ output and `input_is_quantized=False`; no second DQ is inserted.
    Standalone path: `src` is the actual INT8 QKV codes, set
    `input_is_quantized=True` and supply `qkv_exp` for its input DQ.
    `value_infos` are needed: standard ONNX shape inference does not know
    the output shape of the custom operator. Pass them to make_graph.
    """
    if candidates < 1 or (tokens, heads, head_dim) != (3, 16, 64):
        raise ValueError('prototype supports any positive candidate count, T=3, H=16, D=64')
    if not isinstance(score_exp, int):
        raise TypeError('score_exp must be an integer power-of-two exponent')
    if input_is_quantized and not isinstance(qkv_exp, int):
        raise TypeError('quantized QKV input requires integer qkv_exp')
    qkv_scale = f'{prefix}_qkv_scale'
    score_scale = f'{prefix}_score_scale'
    qkv_zero = f'{prefix}_qkv_zero'
    score_zero = f'{prefix}_score_zero'
    dq_name = f'{prefix}_qkv_dq'
    raw = f'{prefix}_score_float'
    q = f'{prefix}_score_q'
    initializers.extend((
        numpy_helper.from_array(np.asarray(2.0**score_exp, dtype=np.float32), score_scale),
        numpy_helper.from_array(np.array(0, dtype=np.int8), score_zero),
    ))
    if input_is_quantized:
        initializers.extend((
            numpy_helper.from_array(np.asarray(2.0**qkv_exp, dtype=np.float32), qkv_scale),
            numpy_helper.from_array(np.array(0, dtype=np.int8), qkv_zero),
        ))
        nodes.append(helper.make_node('DequantizeLinear', [src, qkv_scale, qkv_zero],
                                      [dq_name], name=f'{prefix}_dq'))
        src = dq_name
    nodes.extend((
        helper.make_node(
            'LeWMQKScores', [src], [raw], name=f'{prefix}_scores', domain='lewm',
            candidates=candidates, tokens=tokens, heads=heads, head_dim=head_dim,
            scale_shift=3,
        ),
        helper.make_node('QuantizeLinear', [raw, score_scale, score_zero], [q], name=f'{prefix}_q'),
        helper.make_node('DequantizeLinear', [q, score_scale, score_zero], [dst], name=f'{prefix}_out_dq'),
    ))
    value_infos.append(helper.make_tensor_value_info(raw, TensorProto.FLOAT, [candidates, heads * tokens**2]))
    value_infos.append(helper.make_tensor_value_info(q, TensorProto.INT8, [candidates, heads * tokens**2]))
    return dst


def make_qk_scores_model(*, candidates: int, qkv_exp: int = -4, score_exp: int = -4,
                         src: str = 'qkv_q', dst: str = 'scores') -> onnx.ModelProto:
    """Small AIE compilation target. ORT cannot execute its custom QK op."""
    nodes, initializers, value_infos = [], [], []
    build_qk_scores_onnx(
        nodes, initializers, value_infos, src=src, dst=dst, prefix='attn0',
        candidates=candidates, qkv_exp=qkv_exp, score_exp=score_exp,
        input_is_quantized=True,
    )
    graph = helper.make_graph(
        nodes, 'lewm_qk_scores',
        [helper.make_tensor_value_info(src, TensorProto.INT8, [3 * candidates, 3072])],
        [helper.make_tensor_value_info(dst, TensorProto.FLOAT, [candidates, 144])],
        initializer=initializers, value_info=value_infos,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid('', 17), helper.make_operatorsetid('lewm', 1)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    return model


def make_ort_reference_model(*, candidates: int, qkv_exp: int = -4,
                             score_exp: int = -4) -> onnx.ModelProto:
    """Ordinary ONNX QKV -> [C,H,3,3] scaled scores -> QDQ, runnable by ORT."""
    init = [
        numpy_helper.from_array(np.asarray(2.0**qkv_exp, np.float32), 'x_scale'),
        numpy_helper.from_array(np.asarray(2.0**score_exp, np.float32), 'y_scale'),
        numpy_helper.from_array(np.array(0, np.int8), 'zp'),
        numpy_helper.from_array(np.array([1024, 1024, 1024], np.int64), 'split_sizes'),
        numpy_helper.from_array(np.array([candidates, 3, 16, 64], np.int64), 'shape'),
        numpy_helper.from_array(np.asarray(0.125, np.float32), 'factor'),
    ]
    nodes = [
        helper.make_node('DequantizeLinear', ['qkv_q', 'x_scale', 'zp'], ['x']),
        helper.make_node('Split', ['x', 'split_sizes'], ['q_flat', 'k_flat', 'v_flat'], axis=1),
        helper.make_node('Reshape', ['q_flat', 'shape'], ['q4']),
        helper.make_node('Reshape', ['k_flat', 'shape'], ['k4']),
        helper.make_node('Transpose', ['q4'], ['q'], perm=[0, 2, 1, 3]),
        helper.make_node('Transpose', ['k4'], ['kt'], perm=[0, 2, 3, 1]),
        helper.make_node('MatMul', ['q', 'kt'], ['dot']),
        helper.make_node('Mul', ['dot', 'factor'], ['scaled']),
        helper.make_node('QuantizeLinear', ['scaled', 'y_scale', 'zp'], ['score_q']),
        helper.make_node('DequantizeLinear', ['score_q', 'y_scale', 'zp'], ['scores']),
    ]
    graph = helper.make_graph(
        nodes, 'lewm_qk_ort_reference',
        [helper.make_tensor_value_info('qkv_q', TensorProto.INT8, [3 * candidates, 3072])],
        [helper.make_tensor_value_info('scores', TensorProto.FLOAT, [candidates, 16, 3, 3])],
        initializer=init,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model

def make_ort_reference_model2(*, candidates: int, qkv_exp: int = -4,
                             score_exp: int = -4) -> onnx.ModelProto:
    """Ordinary ONNX QKV -> [C,H,3,3] scaled scores -> QDQ, runnable by ORT."""
    init = [
        numpy_helper.from_array(np.asarray(2.0**score_exp, np.float32), 'y_scale'),
        numpy_helper.from_array(np.array(0, np.int8), 'zp'),
        numpy_helper.from_array(np.array([1024, 1024, 1024], np.int64), 'split_sizes'),
        numpy_helper.from_array(np.array([candidates, 3, 16, 64], np.int64), 'shape'),
        numpy_helper.from_array(np.asarray(0.125, np.float32), 'factor'),
    ]
    nodes = [
        helper.make_node('Split', ['qkv_q', 'split_sizes'], ['q_flat', 'k_flat', 'v_flat'], axis=1),
        helper.make_node('Reshape', ['q_flat', 'shape'], ['q4']),
        helper.make_node('Reshape', ['k_flat', 'shape'], ['k4']),
        helper.make_node('Transpose', ['q4'], ['q'], perm=[0, 2, 1, 3]),
        helper.make_node('Transpose', ['k4'], ['kt'], perm=[0, 2, 3, 1]),
        helper.make_node('MatMul', ['q', 'kt'], ['dot']),
        helper.make_node('Mul', ['dot', 'factor'], ['scaled']),
        helper.make_node('QuantizeLinear', ['scaled', 'y_scale', 'zp'], ['score_q']),
        helper.make_node('DequantizeLinear', ['score_q', 'y_scale', 'zp'], ['scores']),
    ]
    graph = helper.make_graph(
        nodes, 'lewm_qk_ort_reference',
        [helper.make_tensor_value_info('qkv_q', TensorProto.FLOAT, [3 * candidates, 3072])],
        [helper.make_tensor_value_info('scores', TensorProto.FLOAT, [candidates, 16, 3, 3])],
        initializer=init,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model