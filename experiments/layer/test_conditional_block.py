"""Build prefixes of one LeWM ConditionalBlock and check every boundary.

Prototype contract: four candidates, three tokens each; no relative bias,
KV cache, Attention.norm or FeedForward.net[0] LayerNorm. The input x_q is
the residual stream AFTER the upstream absolute-position addition. AdaLN gains already
contain 1 + scale(c); all six modulation streams are supplied as inputs.
Evaluation dropout is absent. Activation is ReLU in the retrained model.

    python -m experiments.conditional_block.test_conditional_block
    python -m experiments.conditional_block.test_conditional_block --boundary post_attention --write
    python -m experiments.conditional_block.test_conditional_block --boundary post_attention --x86
    python -m experiments.conditional_block.test_conditional_block --boundary qkv --write
    python -m experiments.conditional_block.test_conditional_block --attention-from-qkv --write

Optional trained parameters (both required together):
    --weights /path/to/int8_pow2.pt --checkpoint /path/to/retrained.pt

Run from the aie4ml repository root. The ONNX reference has only standard
operators, so ONNX Runtime can run it. The AIE graph uses three lewm custom
operators (QK, causal softmax, P*V); ORT cannot execute that graph directly.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


C, T, D, H, DH = 4, 3, 192, 16, 64
ROWS = C * T
ITERS = 10
EPS = 2.0**-8
BOUNDARIES = (
    'mod_msa', 'qkv', 'attention_values', 'attention_projection', 'post_attention',
    'mlp_hidden', 'mlp_projection', 'layer_output',
)
# Power-of-two scale = 2**exponent. Provisional until calibrated on LeWM.
EXPS = {
    'x': -4, 'gain': -5, 'shift': -5, 'gate': -6, 'ln': -4,
    'mod': -4, 'qkv': -4, 'score': -4, 'pv': -4,
    'projection': -4, 'residual': -4, 'mlp_hidden': -4,
    'mlp_projection': -4,
}


@dataclass
class DenseParams:
    weight: np.ndarray  # PyTorch [out, in] signed int8
    weight_exp: int
    bias: np.ndarray | None  # Trainable FP32 bias, absent for QKV.


@dataclass
class GraphParts:
    nodes: list
    initializers: list
    value_infos: list


def weight_params(seed: int, weights: Path | None, checkpoint: Path | None) -> dict[str, DenseParams]:
    dims = {
        'qkv': (3072, 192), 'out': (192, 1024),
        'fc1': (2048, 192), 'fc2': (192, 2048),
    }
    names = {
        'qkv': 'attn.to_qkv', 'out': 'attn.to_out.0',
        'fc1': 'mlp.net.1', 'fc2': 'mlp.net.4',
    }
    if (weights is None) != (checkpoint is None):
        raise ValueError('Supply --weights and --checkpoint together to include trained linear biases.')
    if weights is None:
        rng = np.random.default_rng(seed)
        return {
            name: DenseParams(
                rng.integers(-2, 3, shape, dtype=np.int8), -7,
                None if name == 'qkv' else rng.normal(0, 0.01, shape[0]).astype(np.float32),
            ) for name, shape in dims.items()
        }

    import torch

    package = torch.load(weights, map_location='cpu', weights_only=True)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = state.get('state_dict', state)
    if package.get('format') != 'lewm_int8_pow2_weights_v1':
        raise ValueError('Expected the scalar_quant.py signed-int8 power-of-two export.')
    result = {}
    for short, shape in dims.items():
        key = f'predictor.transformer.layers.0.{names[short]}'
        entry = package['weights'][f'{key}.weight']
        q = entry['q']
        if q.dtype != torch.int8 or tuple(q.shape) != shape:
            raise ValueError(f'{key}.weight: expected signed int8 {shape}.')
        bias = None if short == 'qkv' else state[f'{key}.bias'].cpu().numpy().astype(np.float32)
        result[short] = DenseParams(q.cpu().numpy().copy(), int(entry['scale_exp2']), bias)
    return result


def input_codes(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    def quant(values: np.ndarray, exp: int) -> np.ndarray:
        return np.clip(np.rint(values / (2.0**exp)), -128, 127).astype(np.int8)
    inputs = {'x_q': quant(rng.normal(0, .7, (ROWS, D)), EXPS['x'])}
    for branch in ('msa', 'mlp'):
        inputs[f'gain_{branch}_q'] = quant(rng.normal(1, .18, (ROWS, D)), EXPS['gain'])
        inputs[f'shift_{branch}_q'] = quant(rng.normal(0, .08, (ROWS, D)), EXPS['shift'])
        inputs[f'gate_{branch}_q'] = quant(rng.normal(.3, .18, (ROWS, D)), EXPS['gate'])
    return inputs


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


def add_attention(parts: GraphParts, qkv: str, *, backend: str) -> str:
    if backend == 'aie':
        from aie4ml.onnx_ops.value_product import build_value_product_onnx
        try:
            from aie4ml.onnx_ops.qk_scores import build_qk_scores_onnx
            from aie4ml.onnx_ops.causal_softmax import build_causal_softmax_onnx
        except ModuleNotFoundError as exc:
            if exc.name not in {'aie4ml.onnx_ops.qk_scores', 'aie4ml.onnx_ops.causal_softmax'}:
                raise
            from aie4ml.onnx_ops.qk_scores import build_qk_scores_onnx
            from aie4ml.onnx_ops.causal_softmax import build_causal_softmax_onnx

        scores = build_qk_scores_onnx(parts.nodes, parts.initializers, parts.value_infos,
                                      src=qkv, dst='attn_scores', prefix='attn_qk',
                                      candidates=C, score_exp=EXPS['score'])
        p = build_causal_softmax_onnx(parts.nodes, parts.initializers, parts.value_infos,
                                      src=scores, dst='attn_probabilities',
                                      prefix='attn_softmax', candidates=C)
        return build_value_product_onnx(
            parts.nodes, parts.initializers, parts.value_infos,
            qkv_src=qkv, probability_src=p, dst='attention_values',
            prefix='attn_pv', candidates=C, output_exp=EXPS['pv'],
        )

    # A separate standard-ONNX graph gives ORT executable QK, masked softmax
    # and P@V. Its float softmax differs slightly from the AIE integer LUT.
    split = add_initializer(parts, np.array([1024, 1024, 1024], np.int64), 'split_sizes')
    qkv_shape = add_initializer(parts, np.array([C, T, H, DH], np.int64), 'qkv_shape')
    scores_shape = add_initializer(parts, np.array([C, H*T*T], np.int64), 'score_shape')
    sm_shape = add_initializer(parts, np.array([C, H, T, T], np.int64), 'softmax_shape')
    pv_shape = add_initializer(parts, np.array([C*T, H*DH], np.int64), 'pv_shape')
    scale = add_initializer(parts, np.asarray(1/8, np.float32), 'attention_scale')
    mask = add_initializer(parts, np.tri(T, T, dtype=np.bool_)[None, None], 'causal_mask')
    minus_inf = add_initializer(parts, np.asarray(-np.inf, np.float32), 'minus_inf')
    n = parts.nodes
    n.extend((
        helper.make_node('Split', [qkv, split], ['q_flat', 'k_flat', 'v_flat'], axis=1),
        helper.make_node('Reshape', ['q_flat', qkv_shape], ['q4']),
        helper.make_node('Reshape', ['k_flat', qkv_shape], ['k4']),
        helper.make_node('Reshape', ['v_flat', qkv_shape], ['v4']),
        helper.make_node('Transpose', ['q4'], ['q_heads'], perm=[0, 2, 1, 3]),
        helper.make_node('Transpose', ['k4'], ['k_transposed'], perm=[0, 2, 3, 1]),
        helper.make_node('Transpose', ['v4'], ['v_heads'], perm=[0, 2, 1, 3]),
        helper.make_node('MatMul', ['q_heads', 'k_transposed'], ['raw_scores']),
        helper.make_node('Mul', ['raw_scores', scale], ['scaled_scores']),
        helper.make_node('Reshape', ['scaled_scores', scores_shape], ['flat_scores']),
    ))
    scores = add_qdq(parts, 'flat_scores', EXPS['score'], 'scores')
    n.extend((
        helper.make_node('Reshape', [scores, sm_shape], ['scores4']),
        helper.make_node('Where', [mask, 'scores4', minus_inf], ['masked_scores']),
        helper.make_node('Softmax', ['masked_scores'], ['softmax4'], axis=-1),
        helper.make_node('Reshape', ['softmax4', scores_shape], ['flat_probabilities']),
    ))
    p = add_qdq(parts, 'flat_probabilities', -8, 'probabilities', unsigned=True)
    n.extend((
        helper.make_node('Reshape', [p, sm_shape], ['probabilities4']),
        helper.make_node('MatMul', ['probabilities4', 'v_heads'], ['values4']),
        helper.make_node('Transpose', ['values4'], ['values_tokens'], perm=[0, 2, 1, 3]),
        helper.make_node('Reshape', ['values_tokens', pv_shape], ['values_flat']),
    ))
    return add_qdq(parts, 'values_flat', EXPS['pv'], 'attention_values')


def build_model(params: dict[str, DenseParams], *, backend: str, stop_after: str) -> onnx.ModelProto:
    """Same builder for every prefix; the graph exposes exactly one requested boundary."""
    if backend not in ('ort', 'aie') or stop_after not in BOUNDARIES:
        raise ValueError('Unknown backend or boundary.')
    parts = GraphParts([], [], [])
    inputs = [('x_q', TensorProto.INT8, [ROWS, D])]
    x0 = add_dq(parts, 'x_q', EXPS['x'], 'input_x')
    conditioning = {}
    for branch in ('msa', 'mlp'):
        for role in ('gain', 'shift', 'gate'):
            name = f'{role}_{branch}_q'
            inputs.append((name, TensorProto.INT8, [ROWS, D]))
            conditioning[role, branch] = add_dq(parts, name, EXPS[role], f'{role}_{branch}')

    norm1 = add_ln(parts, x0, 'norm1')
    mod1 = add_affine(parts, norm1, conditioning['gain', 'msa'], conditioning['shift', 'msa'],
                      EXPS['mod'], 'mod_msa')
    boundaries = {'mod_msa': (mod1, [ROWS, D])}
    if BOUNDARIES.index(stop_after) >= BOUNDARIES.index('qkv'):
        qkv = add_dense(parts, mod1, params['qkv'], 'qkv', EXPS['qkv'], x_exp=EXPS['mod'])
        boundaries['qkv'] = (qkv, [ROWS, 3072])
    if BOUNDARIES.index(stop_after) >= BOUNDARIES.index('attention_values'):
        if backend == 'aie':
            from aie4ml.onnx_ops.qkv_repack import build_qkv_repack_onnx
            qkv = build_qkv_repack_onnx(
                parts.nodes, parts.value_infos, src=qkv, dst='qkv_repacked',
                prefix='qkv', candidates=C,
            )
        values = add_attention(parts, qkv, backend=backend)
        boundaries['attention_values'] = (values, [ROWS, 1024])
    if BOUNDARIES.index(stop_after) >= BOUNDARIES.index('attention_projection'):
        projection = add_dense(parts, values, params['out'], 'output_projection', EXPS['projection'],
                               x_exp=EXPS['pv'])
        boundaries['attention_projection'] = (projection, [ROWS, D])
    if BOUNDARIES.index(stop_after) >= BOUNDARIES.index('post_attention'):
        x1 = add_affine(parts, projection, conditioning['gate', 'msa'], x0,
                        EXPS['residual'], 'residual_msa')
        boundaries['post_attention'] = (x1, [ROWS, D])
    if BOUNDARIES.index(stop_after) >= BOUNDARIES.index('mlp_hidden'):
        norm2 = add_ln(parts, x1, 'norm2')
        mod2 = add_affine(parts, norm2, conditioning['gain', 'mlp'], conditioning['shift', 'mlp'],
                          EXPS['mod'], 'mod_mlp')
        hidden = add_dense(parts, mod2, params['fc1'], 'mlp_fc1', EXPS['mlp_hidden'],
                           x_exp=EXPS['mod'], relu=True)
        boundaries['mlp_hidden'] = (hidden, [ROWS, 2048])
    if BOUNDARIES.index(stop_after) >= BOUNDARIES.index('mlp_projection'):
        mlp = add_dense(parts, hidden, params['fc2'], 'mlp_fc2', EXPS['mlp_projection'],
                        x_exp=EXPS['mlp_hidden'])
        boundaries['mlp_projection'] = (mlp, [ROWS, D])
    if BOUNDARIES.index(stop_after) >= BOUNDARIES.index('layer_output'):
        x2 = add_affine(parts, mlp, conditioning['gate', 'mlp'], x1,
                        EXPS['residual'], 'residual_mlp')
        boundaries['layer_output'] = (x2, [ROWS, D])

    output_name, shape = boundaries[stop_after]
    graph = helper.make_graph(
        parts.nodes, f'conditional_{backend}_{stop_after}',
        [helper.make_tensor_value_info(*entry) for entry in inputs],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, shape)],
        initializer=parts.initializers, value_info=parts.value_infos,
    )
    opsets = [helper.make_operatorsetid('', 17)]
    if backend == 'aie':
        opsets.append(helper.make_operatorsetid('lewm', 1))
    model = helper.make_model(graph, opset_imports=opsets, ir_version=9)
    onnx.checker.check_model(model)
    return model


def numpy_reference(inputs: dict[str, np.ndarray], params: dict[str, DenseParams]) -> dict[str, np.ndarray]:
    """Independent stagewise NumPy calculation; round once at every graph QDQ."""
    def dq(q, exp):
        return q.astype(np.float32) * np.float32(2.0**exp)
    def qdq(x, exp):
        scale = np.float32(2.0**exp)
        q = np.clip(np.rint(x / scale), -128, 127).astype(np.int8)
        return dq(q, exp)
    def ln(x):
        mean = x.mean(axis=-1, keepdims=True)
        var = np.mean((x - mean)**2, axis=-1, keepdims=True)
        return qdq((x - mean) / np.sqrt(var + np.float32(EPS)), EXPS['ln'])
    def dense(x, p, exp, *, x_exp, relu=False):
        # Match Gemm's quantized initializer at the int32 accumulator scale.
        result = x @ dq(p.weight, p.weight_exp).T
        if p.bias is not None:
            bias_scale = np.float32(2.0 ** (x_exp + p.weight_exp))
            bias_codes = np.rint(p.bias.astype(np.float64) / float(bias_scale)).astype(np.int32)
            result += dq(bias_codes, x_exp + p.weight_exp)
        return qdq(np.maximum(result, 0) if relu else result, exp)
    def affine(x, gain, bias, exp):
        return qdq(x * gain + bias, exp)

    x0 = dq(inputs['x_q'], EXPS['x'])
    cond = {(role, branch): dq(inputs[f'{role}_{branch}_q'], EXPS[role])
            for branch in ('msa', 'mlp') for role in ('gain', 'shift', 'gate')}
    norm1 = ln(x0)
    mod1 = affine(norm1, cond['gain', 'msa'], cond['shift', 'msa'], EXPS['mod'])
    qkv = dense(mod1, params['qkv'], EXPS['qkv'], x_exp=EXPS['mod'])
    result = {'mod_msa': mod1, 'qkv': qkv}
    q, k, v = [a.reshape(C, T, H, DH).transpose(0, 2, 1, 3)
               for a in np.split(qkv, 3, axis=-1)]
    scores = qdq((q @ k.swapaxes(-2, -1)) * np.float32(1/8), EXPS['score'])
    mask = np.tri(T, T, dtype=bool)[None, None]
    logits = np.where(mask, scores, -np.inf)
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    p = exp / np.sum(exp, axis=-1, keepdims=True)
    p = np.clip(np.rint(p * 256.0), 0, 255).astype(np.uint8).astype(np.float32) / 256.0
    values = qdq((p @ v).transpose(0, 2, 1, 3).reshape(ROWS, 1024), EXPS['pv'])
    result['attention_values'] = values
    projection = dense(values, params['out'], EXPS['projection'], x_exp=EXPS['pv'])
    result['attention_projection'] = projection
    x1 = affine(projection, cond['gate', 'msa'], x0, EXPS['residual'])
    result['post_attention'] = x1
    norm2 = ln(x1)
    mod2 = affine(norm2, cond['gain', 'mlp'], cond['shift', 'mlp'], EXPS['mod'])
    hidden = dense(mod2, params['fc1'], EXPS['mlp_hidden'], x_exp=EXPS['mod'], relu=True)
    result['mlp_hidden'] = hidden
    mlp = dense(hidden, params['fc2'], EXPS['mlp_projection'], x_exp=EXPS['mlp_hidden'])
    result['mlp_projection'] = mlp
    result['layer_output'] = affine(mlp, cond['gate', 'mlp'], x1, EXPS['residual'])
    return result


def codes(y: np.ndarray, boundary: str) -> np.ndarray:
    exp = {
        'mod_msa': EXPS['mod'], 'qkv': EXPS['qkv'],
        'attention_values': EXPS['pv'], 'attention_projection': EXPS['projection'],
        'post_attention': EXPS['residual'], 'mlp_hidden': EXPS['mlp_hidden'],
        'mlp_projection': EXPS['mlp_projection'], 'layer_output': EXPS['residual'],
    }[boundary]
    return np.clip(np.rint(y / (2.0**exp)), -128, 127).astype(np.int8)


def compare(label: str, actual: np.ndarray, reference: np.ndarray, tolerance: int) -> None:
    delta = actual.astype(np.int16) - reference.astype(np.int16)
    error = np.abs(delta)
    worst = int(error.max(initial=0))
    print(f'{label}: max code diff={worst}, mismatches={np.count_nonzero(delta)}/{delta.size}, '
          f'saturation={np.count_nonzero((actual == -128) | (actual == 127))}/{actual.size}')
    if worst > tolerance:
        idx = tuple(map(int, np.unravel_index(int(error.argmax()), error.shape)))
        raise AssertionError(f'{label}: {idx}: actual={int(actual[idx])}, ref={int(reference[idx])}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--boundary', choices=BOUNDARIES, default='post_attention')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--reference-tolerance', type=int, default=2)
    parser.add_argument('--aie-tolerance', type=int, default=8)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--x86', action='store_true')
    parser.add_argument('--aie', action='store_true')
    parser.add_argument('--max-tiles', type=int, default=160)
    parser.add_argument('--attention-from-qkv', action='store_true',
                        help='Compile the tested QK -> softmax -> P*V design with QKV as a graph input. '
                             'This isolates the dense-QKV-to-QK layout boundary.')
    parser.add_argument('--qkv-codes', type=Path,
                        help='Optional .npy INT8 QKV output from a separate AIE QKV simulation; '
                             'used with --attention-from-qkv.')
    args = parser.parse_args()
    if args.qkv_codes is not None and not args.attention_from_qkv:
        parser.error('--qkv-codes requires --attention-from-qkv')
    weights = weight_params(args.seed, args.weights, args.checkpoint)
    inputs = input_codes(args.seed + 1)
    ref = numpy_reference(inputs, weights)

    # Each model is a prefix of exactly the same layer builder. This verifies
    # all six boundaries without introducing five extra AIE output ports into
    # the large combined graph.
    for boundary in BOUNDARIES:
        model = build_model(weights, backend='ort', stop_after=boundary)
        session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
        result = session.run(None, inputs)[0]
        compare(f'ORT / NumPy {boundary}', codes(result, boundary),
                codes(ref[boundary], boundary), args.reference_tolerance)

    if not (args.write or args.x86 or args.aie):
        return
    from aie4ml.frontends.onnx import from_onnx

    if args.attention_from_qkv:
        from aie4ml.onnx_ops.value_product import make_qk_softmax_value_model
        from aie4ml.qk_scores.test_qk_scores import integer_reference as qk_reference
        from aie4ml.causal_softmax.test_causal_softmax import integer_reference as softmax_reference
        from aie4ml.value_product.test_value_product import integer_reference as pv_reference

        qkv_q = (np.load(args.qkv_codes) if args.qkv_codes is not None
                 else codes(ref['qkv'], 'qkv'))
        if qkv_q.shape != (ROWS, 3072) or qkv_q.dtype != np.int8:
            raise ValueError(f'Expected QKV codes with shape {(ROWS, 3072)} and dtype int8.')
        score_q = qk_reference(qkv_q, candidates=C, qkv_exp=EXPS['qkv'], score_exp=EXPS['score'])
        p_q = softmax_reference(score_q, score_exp=EXPS['score'])
        expected = pv_reference(qkv_q, p_q, qkv_exp=EXPS['qkv'], output_exp=EXPS['pv'])
        graph = make_qk_softmax_value_model(candidates=C, qkv_exp=EXPS['qkv'],
                                            score_exp=EXPS['score'], output_exp=EXPS['pv'])
        outdir = Path('experiments/conditional_block/attention_from_qkv')
        aie_model = from_onnx(
            graph,
            {'Part': 'xilinx_vek280_base',
             'AIEConfig': {'Iterations': 10, 'Optimize': 'throughput', 'MaxTiles': args.max_tiles},
             'LayerDirectives': {}},
            output_dir=str(outdir), project_name='attention_from_qkv',
        )
        aie_model.write()
        print('Wrote separate attention project:', outdir)
        if args.x86:
            aie_model.compile()
            actual = np.asarray(aie_model.predict({'qkv_q': qkv_q}, simulator='x86',
                                                  quantize_in=False, dequantize_out=False)).reshape(expected.shape)
            compare('standalone attention x86 / integer LUT', actual, expected, 0)
        if args.aie:
            aie_model.build()
            actual = np.asarray(aie_model.predict({'qkv_q': qkv_q}, simulator='aie',
                                                  quantize_in=False, dequantize_out=False)).reshape(expected.shape)
            compare('standalone attention aiesim / integer LUT', actual, expected, 0)
            print(aie_model.report())
        return

    model = build_model(weights, backend='aie', stop_after=args.boundary)
    name = f'conditional_{args.boundary}'
    outdir = Path('experiments/conditional_block') / name
    aie_model = from_onnx(
        model,
        {'Part': 'xilinx_vek280_base',
         'AIEConfig': {'Iterations': ITERS, 'Optimize': 'throughput', 'MaxTiles': args.max_tiles, "SearchBuilds": 64, }, # "SearchBuilds": 32,
         'LayerDirectives': {'qkv': {'microtiling': {
             'microtile_m': 2, 'microtile_k': 8, 'microtile_n': 8,
         }, 'parallelism': {'cas_num': 8, 'cas_length': 6}}}
             if BOUNDARIES.index(args.boundary) >= BOUNDARIES.index('qkv') else {}},
        output_dir=str(outdir), project_name=name,
    )
    aie_model.write()
    print('Wrote AIE project:', outdir)
    expected = codes(ref[args.boundary], args.boundary)
    if args.x86:
        aie_model.compile()
        actual = np.asarray(aie_model.predict(inputs, simulator='x86', quantize_in=False,
                                              dequantize_out=False)).reshape(ITERS, ROWS, D)
        compare(f'x86 / NumPy {args.boundary}', actual, expected, args.aie_tolerance)
    if args.aie:
        aie_model.build()
        actual = np.asarray(aie_model.predict(inputs, simulator='aie', quantize_in=False,
                                              dequantize_out=False)).reshape(ITERS, ROWS, D)
        compare(f'aiesim / NumPy {args.boundary}', actual, expected, args.aie_tolerance)
        print(aie_model.report())


if __name__ == '__main__':
    main()