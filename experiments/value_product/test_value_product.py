"""LeWM probability x V: integer/ORT check, standalone AIE, optional full attention chain.

    python -m experiments.value_product.test_value_product --candidates 1 4
    python -m experiments.value_product.test_value_product --candidates 4 --chain --write
    python -m experiments.value_product.test_value_product --candidates 4 --chain --x86 --aie

`--x86`/`--aie` need the local Vitis toolchain; `--write` only emits the graph.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import math

import numpy as np
import onnxruntime as ort

from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.value_product import (
    make_ort_reference_model, make_qk_softmax_value_model, make_value_product_model,
)

def make_distinct_candidates(candidates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    qkv = rng.integers(-48, 49, size=(3 * candidates, 3072), dtype=np.int8)
    # Candidate-specific keys and queries catch accidental cross-candidate
    # reads even when random inputs would produce similarly distributed scores.
    for c in range(candidates):
        qkv[3 * c:3 * c + 3, :1024] += np.int8(c % 4)
        qkv[3 * c:3 * c + 3, 1024:2048] -= np.int8(c % 4)
    # Candidate 0, head 0: sums +64, +192, -64 (tie-to-even after >>7).
    # Head 1: 64*127*127 exceeds the positive output range.
    qkv[0, :64], qkv[1, :64], qkv[2, :64] = 1, 3, -1
    qkv[:3, 1024:1088] = 1
    qkv[0, 64:128] = 127
    qkv[0, 1088:1152] = 127
    return qkv

def softmax_integer_reference(scores_q: np.ndarray, *, score_exp: int) -> np.ndarray:
    """Same uint16 Q15 exponential LUT and integer nearest-even division as C++."""
    candidates = scores_q.shape[0]
    scores = scores_q.reshape(candidates, 16, 3, 3)
    result = np.zeros_like(scores, dtype=np.uint8)
    scale = 2.0**score_exp
    lut = [round(32768.0 * math.exp(-gap * scale)) for gap in range(256)]
    for c in range(candidates):
        for h in range(16):
            for qi in range(3):
                valid = [int(scores[c, h, qi, kj]) for kj in range(qi + 1)]
                maximum = max(valid)
                weights = [lut[maximum - code] for code in valid]
                denominator = sum(weights)
                for kj, weight in enumerate(weights):
                    quotient, remainder = divmod(weight * 256, denominator)
                    if 2 * remainder > denominator or (2 * remainder == denominator and quotient & 1):
                        quotient += 1
                    result[c, h, qi, kj] = min(quotient, 255)
    return result.reshape(candidates, 144)

def qk_integer_reference(qkv: np.ndarray, *, candidates: int, qkv_exp: int, score_exp: int) -> np.ndarray:
    """Use the QKV codes themselves; never mix candidates or round partial sums."""
    q, k, _v = np.split(qkv, 3, axis=1)
    q = q.reshape(candidates, 3, 16, 64).transpose(0, 2, 1, 3).astype(np.int32)
    k = k.reshape(candidates, 3, 16, 64).transpose(0, 2, 1, 3).astype(np.int32)
    accum = q @ k.swapaxes(-1, -2)
    multiplier = float(2.0 ** (2 * qkv_exp - 3 - score_exp))
    codes = np.clip(np.rint(accum.astype(np.float64) * multiplier), -128, 127).astype(np.int8)
    return codes.reshape(candidates, 144)

def integer_reference(qkv_q: np.ndarray, p_q: np.ndarray, *,
                      qkv_exp: int, output_exp: int) -> np.ndarray:
    """Integer P @ V in candidate/head order; requantize once per output code."""
    c = p_q.shape[0]
    assert qkv_q.shape == (3*c, 3072) and qkv_q.dtype == np.int8
    assert p_q.shape == (c, 144) and p_q.dtype == np.uint8
    p = p_q.reshape(c, 16, 3, 3).astype(np.int32)
    v = qkv_q[:, 2048:].reshape(c, 3, 16, 64).transpose(0, 2, 1, 3).astype(np.int32)
    accum = p @ v  # [candidate, head, query, channel]; at most 3*255*128.
    codes = np.clip(np.rint(accum.astype(np.float64) *
                            (2.0 ** (qkv_exp - 8 - output_exp))), -128, 127).astype(np.int8)
    return codes.transpose(0, 2, 1, 3).reshape(3*c, 1024)


def input_probabilities(candidates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.zeros((candidates, 16, 3, 3), dtype=np.uint8)
    p[..., 0, 0] = 255
    # Include large/small weights, zeros and ties, respecting the causal mask.
    p[..., 1, :2] = rng.integers(0, 256, size=(candidates, 16, 2), dtype=np.uint8)
    p[..., 2, :] = rng.integers(0, 256, size=(candidates, 16, 3), dtype=np.uint8)
    p[0, 0, 1, :2] = [128, 128]
    p[0, 1, 2, :] = [255, 0, 1]
    return p.reshape(candidates, 144)


def make_aie(onnx_model, *, candidates: int, chain: bool):
    name = f'{"attention" if chain else "value_product"}_c{candidates}'
    model = from_onnx(
        onnx_model,
        {'Part': 'xilinx_vek280_base', 'AIEConfig': {
            'Iterations': 1, 'Optimize': 'throughput',
            'MaxTiles': max(10, candidates * (3 if chain else 1)),
        }, 'LayerDirectives': {}},
        output_dir=str(Path('experiments/value_product') / name), project_name=name,
    )
    expected = ['qk_scores', 'causal_softmax', 'value_product'] if chain else ['value_product']
    actual = [n.op_type for n in model.context.ir.logical.nodes]
    assert actual == expected, actual
    pv = model.context.ir.logical.nodes[-1]
    assert [t.shape for t in pv.inputs] == [(3*candidates, 3072), (candidates, 144)]
    assert pv.outputs[0].shape == (3*candidates, 1024)
    return model


def compare(label: str, actual: np.ndarray, reference: np.ndarray) -> None:
    delta = actual.astype(np.int16) - reference.astype(np.int16)
    print(f'{label}: max code diff={np.max(np.abs(delta))}, '
          f'mismatches={np.count_nonzero(delta)}/{delta.size}')
    np.testing.assert_array_equal(actual, reference)


def run(candidates: int, *, qkv_exp: int, score_exp: int,
        output_exp: int, chain: bool, write: bool, x86: bool, aie: bool) -> None:
    qkv_q = make_distinct_candidates(candidates, seed=610 + candidates)
    p_q = input_probabilities(candidates, seed=710 + candidates)
    expected = integer_reference(qkv_q, p_q, qkv_exp=qkv_exp, output_exp=output_exp)

    ort_model = make_ort_reference_model(candidates=candidates, qkv_exp=qkv_exp,
                                         output_exp=output_exp)
    session = ort.InferenceSession(ort_model.SerializeToString(), providers=['CPUExecutionProvider'])
    y_dq = session.run(['attention'], {'qkv_q': qkv_q, 'probabilities_q': p_q})[0]
    codes = np.rint(y_dq / (2.0 ** output_exp)).astype(np.int8)
    compare(f'C={candidates}: ORT / integer', codes, expected)

    model = make_aie(make_value_product_model(candidates=candidates, qkv_exp=qkv_exp,
                                               output_exp=output_exp),
                     candidates=candidates, chain=False)
    print(f'C={candidates}: standalone value-product logical node resolved')
    if write or x86 or aie:
        model.write()
    if x86:
        model.compile()
        result = np.asarray(model.predict({'qkv_q': qkv_q, 'probabilities_q': p_q},
                                           simulator='x86', quantize_in=False,
                                           dequantize_out=False)).reshape(expected.shape)
        compare(f'C={candidates}: x86 / integer', result, expected)
    if aie:
        model.build()
        result = np.asarray(model.predict({'qkv_q': qkv_q, 'probabilities_q': p_q},
                                           simulator='aie', quantize_in=False,
                                           dequantize_out=False)).reshape(expected.shape)
        compare(f'C={candidates}: aiesim / integer', result, expected)
        print(model.report())

    if chain:
        scores_q = qk_integer_reference(qkv_q, candidates=candidates,
                                        qkv_exp=qkv_exp, score_exp=score_exp)
        p_chain = softmax_integer_reference(scores_q, score_exp=score_exp)
        chained_expected = integer_reference(qkv_q, p_chain,
                                             qkv_exp=qkv_exp, output_exp=output_exp)
        chain_model = make_aie(make_qk_softmax_value_model(
            candidates=candidates, qkv_exp=qkv_exp, score_exp=score_exp, output_exp=output_exp),
            candidates=candidates, chain=True,
        )
        print(f'C={candidates}: QK -> causal softmax -> value-product graph resolved')
        if write or x86 or aie:
            chain_model.write()
        if x86:
            chain_model.compile()
            result = np.asarray(chain_model.predict({'qkv_q': qkv_q}, simulator='x86',
                                                     quantize_in=False,
                                                     dequantize_out=False)).reshape(chained_expected.shape)
            compare(f'C={candidates}: chained x86 / integer', result, chained_expected)
        if aie:
            chain_model.build()
            result = np.asarray(chain_model.predict({'qkv_q': qkv_q}, simulator='aie',
                                                     quantize_in=False,
                                                     dequantize_out=False)).reshape(chained_expected.shape)
            compare(f'C={candidates}: chained aiesim / integer', result, chained_expected)
            print(chain_model.report())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--qkv-exp', type=int, default=-4)
    parser.add_argument('--score-exp', type=int, default=-4)
    parser.add_argument('--output-exp', type=int, default=-4)
    parser.add_argument('--chain', action='store_true')
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--x86', action='store_true')
    parser.add_argument('--aie', action='store_true')
    args = parser.parse_args()
    for c in args.candidates:
        run(c, qkv_exp=args.qkv_exp, score_exp=args.score_exp,
            output_exp=args.output_exp, chain=args.chain,
            write=args.write, x86=args.x86, aie=args.aie)


if __name__ == '__main__':
    main()