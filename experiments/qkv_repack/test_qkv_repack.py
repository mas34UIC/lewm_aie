"""Exercise QKV Dense -> row repack -> QK -> softmax -> P@V in one AIE graph.

Run from the aie4ml checkout:
    uv run python -m experiments.qkv_repack.test_qkv_repack --write
    uv run python -m experiments.qkv_repack.test_qkv_repack --x86

No trained weights are needed for the transport/bit-exactness experiment.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.qkv_repack import build_qkv_repack_onnx
from aie4ml.onnx_ops.value_product import build_value_product_onnx
try:
    from aie4ml.onnx_ops.qk_scores import build_qk_scores_onnx
    from aie4ml.onnx_ops.causal_softmax import build_causal_softmax_onnx
except ModuleNotFoundError as exc:
    if exc.name not in {'aie4ml.onnx_ops.qk_scores', 'aie4ml.onnx_ops.causal_softmax'}:
        raise
    from aie4ml.onnx_ops.qk_scores import build_qk_scores_onnx
    from aie4ml.onnx_ops.causal_softmax import build_causal_softmax_onnx

CANDIDATES, TOKENS, INPUT_COLS, QKV_COLS = 4, 3, 192, 3072
ROWS = CANDIDATES * TOKENS
INPUT_EXP, WEIGHT_EXP, QKV_EXP, SCORE_EXP, VALUE_EXP = -4, -7, -4, -4, -4


def attention_reference(qkv: np.ndarray) -> np.ndarray:
    """Integer QK, causal LUT softmax and P@V; repack itself copies codes exactly."""
    q0, k0, v0 = np.split(qkv, 3, axis=-1)
    q = q0.reshape(CANDIDATES, 3, 16, 64).transpose(0, 2, 1, 3).astype(np.int32)
    k = k0.reshape(CANDIDATES, 3, 16, 64).transpose(0, 2, 1, 3).astype(np.int32)
    score_acc = q @ k.swapaxes(-1, -2)
    score_factor = 2.0 ** (2 * QKV_EXP - 3 - SCORE_EXP)
    scores = np.clip(np.rint(score_acc.astype(np.float64) * score_factor), -128, 127).astype(np.int8)

    lut = [round(32768.0 * math.exp(-gap * 2.0**SCORE_EXP)) for gap in range(256)]
    probabilities = np.zeros_like(scores, dtype=np.uint8)
    for c in range(CANDIDATES):
        for h in range(16):
            for qi in range(TOKENS):
                valid = [int(scores[c, h, qi, kj]) for kj in range(qi + 1)]
                maximum = max(valid)
                weights = [lut[maximum - code] for code in valid]
                denominator = sum(weights)
                for kj, weight in enumerate(weights):
                    quotient, remainder = divmod(weight * 256, denominator)
                    if 2 * remainder > denominator or (2 * remainder == denominator and quotient & 1):
                        quotient += 1
                    probabilities[c, h, qi, kj] = min(quotient, 255)

    v = v0.reshape(CANDIDATES, 3, 16, 64).transpose(0, 2, 1, 3).astype(np.int32)
    accum = probabilities.astype(np.int32) @ v
    result_factor = 2.0 ** (QKV_EXP - 8 - VALUE_EXP)
    codes = np.clip(np.rint(accum.astype(np.float64) * result_factor), -128, 127).astype(np.int8)
    return codes.transpose(0, 2, 1, 3).reshape(ROWS, 1024)


def build_model(weight: np.ndarray, *, attention: bool):
    nodes, inits, infos = [], [], []

    def init(name: str, data) -> str:
        inits.append(numpy_helper.from_array(np.asarray(data), name))
        return name

    def dq(name: str, prefix: str, exp: int) -> str:
        scale = init(f'{prefix}_scale', np.float32(2.0**exp))
        zp = init(f'{prefix}_zp', np.int8(0))
        result = f'{prefix}_dq'
        nodes.append(helper.make_node('DequantizeLinear', [name, scale, zp], [result], name=result))
        return result

    x = dq('x_q', 'input', INPUT_EXP)
    w = init('qkv_w_q', np.ascontiguousarray(weight.T))
    nodes.append(helper.make_node('MatMul', [x, dq(w, 'weight', WEIGHT_EXP)],
                                  ['qkv_raw'], name='qkv'))
    scale = init('qkv_scale', np.float32(2.0**QKV_EXP))
    zp = init('qkv_zp', np.int8(0))
    nodes.extend((
        helper.make_node('QuantizeLinear', ['qkv_raw', scale, zp], ['qkv_q']),
        helper.make_node('DequantizeLinear', ['qkv_q', scale, zp], ['qkv_dq']),
    ))
    repacked = build_qkv_repack_onnx(
        nodes, infos, src='qkv_dq', dst='qkv_repacked',
        prefix='qkv', candidates=CANDIDATES,
    )
    output = repacked
    if attention:
        scores = build_qk_scores_onnx(
            nodes, inits, infos, src=repacked, dst='scores', prefix='attn_qk',
            candidates=CANDIDATES, score_exp=SCORE_EXP,
        )
        probabilities = build_causal_softmax_onnx(
            nodes, inits, infos, src=scores, dst='probabilities',
            prefix='attn_sm', candidates=CANDIDATES,
        )
        output = build_value_product_onnx(
            nodes, inits, infos, qkv_src=repacked, probability_src=probabilities,
            dst='attention_values', prefix='attn_pv', candidates=CANDIDATES,
            output_exp=VALUE_EXP,
        )
    shape = [ROWS, 1024 if attention else QKV_COLS]
    graph = helper.make_graph(
        nodes, 'dense_repack_attention',
        [helper.make_tensor_value_info('x_q', TensorProto.INT8, [ROWS, INPUT_COLS])],
        [helper.make_tensor_value_info(output, TensorProto.FLOAT, shape)],
        initializer=inits, value_info=infos,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid('', 17),
                              helper.make_operatorsetid('lewm', 1)], ir_version=9,
    )
    import onnx
    onnx.checker.check_model(model)
    return model


def reference(x: np.ndarray, weight: np.ndarray, *, attention: bool):
    accum = x.astype(np.int32) @ weight.T.astype(np.int32)
    factor = 2.0 ** (INPUT_EXP + WEIGHT_EXP - QKV_EXP)
    qkv = np.clip(np.rint(accum.astype(np.float64) * factor), -128, 127).astype(np.int8)
    if not attention:
        return qkv
    return attention_reference(qkv)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--boundary', choices=('repack', 'attention'), default='attention')
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--x86', action='store_true')
    ap.add_argument('--aie', action='store_true')
    ap.add_argument('--max-tiles', type=int, default=100)
    args = ap.parse_args()
    rng = np.random.default_rng(27)
    x = rng.integers(-12, 13, (ROWS, INPUT_COLS), dtype=np.int8)
    w = rng.integers(-3, 4, (QKV_COLS, INPUT_COLS), dtype=np.int8)
    attention = args.boundary == 'attention'
    model = build_model(w, attention=attention)
    result_dir = Path('experiments/qkv_repack') / args.boundary
    aie = from_onnx(
        model,
        {'Part': 'xilinx_vek280_base',
         'AIEConfig': {'Iterations': 1, 'Optimize': 'throughput', 'MaxTiles': args.max_tiles},
         'LayerDirectives': {'qkv': {'microtiling': {
             'microtile_m': 2, 'microtile_k': 8, 'microtile_n': 8,
         }, 'parallelism': {'cas_num': 8, 'cas_length': 6}}}},
        output_dir=str(result_dir), project_name=f'qkv_{args.boundary}',
    )
    aie.write()
    print('Wrote', result_dir)
    if args.x86:
        aie.compile()
    if args.aie:
        aie.build()
    expected = reference(x, w, attention=attention)
    for run in ('x86', 'aie'):
        if not getattr(args, run):
            continue
        actual = np.asarray(aie.predict(
            {'x_q': x}, simulator=run, quantize_in=False, dequantize_out=False,
        )).reshape(expected.shape)
        delta = actual.astype(np.int16) - expected.astype(np.int16)
        print(f'{run}: max code diff={np.max(np.abs(delta))}, mismatches={np.count_nonzero(delta)}/{delta.size}')
        if np.max(np.abs(delta)) > (0 if not attention else 8):
            raise AssertionError('AIE output differs from the integer reference.')
    if args.aie:
        print(aie.report())


if __name__ == '__main__':
    main()