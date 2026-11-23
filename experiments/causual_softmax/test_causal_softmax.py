"""Causal three-token softmax: ORT, integer reference, AIE4ML, optional simulators.

    python -m experiments.causal_softmax.test_causal_softmax --candidates 1 4 8 --write
    python -m experiments.causal_softmax.test_causal_softmax --candidates 4 --x86
    python -m experiments.causal_softmax.test_causal_softmax --candidates 4 --x86 --aie --chain

Vitis is required for --x86 or --aie. --chain adds QK -> causal softmax.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.causal_softmax import (
    make_causal_softmax_model, make_ort_reference_model, make_qk_causal_softmax_model,
)

def integer_reference(scores_q: np.ndarray, *, score_exp: int) -> np.ndarray:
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


def input_scores(candidates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scores = rng.integers(-80, 81, size=(candidates, 16, 3, 3), dtype=np.int16).astype(np.int8)
    # Saturated logits, equal logits, and the largest possible int8 gap.
    scores[0, 0] = np.array([[127, -128, -128], [-128, 127, -128],
                             [-128, 0, 127]], dtype=np.int8)
    scores[0, 1] = 0
    return scores.reshape(candidates, 144)


def ort_codes(session: ort.InferenceSession, scores_q: np.ndarray) -> np.ndarray:
    result = session.run(['probabilities'], {'scores_q': scores_q})[0]
    return np.clip(np.rint(result * 256.0), 0, 255).astype(np.uint8)


def compare_codes(label: str, actual: np.ndarray, expected: np.ndarray, *, exact: bool) -> None:
    delta = actual.astype(np.int16) - expected.astype(np.int16)
    print(f'{label}: max code diff={np.max(np.abs(delta))}, '
          f'mismatches={np.count_nonzero(delta)}/{delta.size}')
    if exact:
        np.testing.assert_array_equal(actual, expected)


def make_aie(onnx_model, name: str, candidates: int, *, chain: bool = False):
    model = from_onnx(
        onnx_model,
        {'Part': 'xilinx_vek280_base', 'AIEConfig': {
            'Iterations': 1, 'Optimize': 'throughput',
            'MaxTiles': max(10, 2 * candidates if chain else candidates),
        }, 'LayerDirectives': {}},
        output_dir=str(Path('experiments/causal_softmax') / name), project_name=name,
    )
    expected_ops = ['qk_scores', 'causal_softmax'] if chain else ['causal_softmax']
    actual_ops = [node.op_type for node in model.context.ir.logical.nodes]
    assert actual_ops == expected_ops, actual_ops
    return model


def simulate(model, inputs: dict, expected: np.ndarray, *, x86: bool, aie: bool) -> None:
    model.write()
    if x86:
        model.compile()
        actual = np.asarray(model.predict(inputs, simulator='x86', quantize_in=False,
                                          dequantize_out=False)).reshape(expected.shape)
        compare_codes('x86 / integer LUT reference', actual, expected, exact=True)
    if aie:
        model.build()
        actual = np.asarray(model.predict(inputs, simulator='aie', quantize_in=False,
                                          dequantize_out=False)).reshape(expected.shape)
        compare_codes('aiesim / integer LUT reference', actual, expected, exact=True)
        print(model.report())


def run(candidates: int, *, score_exp: int, write: bool, x86: bool, aie: bool, chain: bool) -> None:
    scores_q = input_scores(candidates, seed=330 + candidates)
    expected = integer_reference(scores_q, score_exp=score_exp)
    session = ort.InferenceSession(
        make_ort_reference_model(candidates=candidates, score_exp=score_exp).SerializeToString(),
        providers=['CPUExecutionProvider'],
    )
    ort_expected = ort_codes(session, scores_q)
    compare_codes(f'C={candidates}: ORT / integer LUT reference', expected, ort_expected, exact=False)
    assert np.all(expected.reshape(candidates, 16, 3, 3)[:, :, 0, 0] == 255)
    future_q, future_k = np.triu_indices(3, k=1)
    assert np.all(expected.reshape(candidates, 16, 3, 3)[..., future_q, future_k] == 0)
    changed = scores_q.reshape(candidates, 16, 3, 3).copy()
    changed[..., future_q, future_k] = np.int8(127)
    np.testing.assert_array_equal(integer_reference(changed.reshape(candidates, 144), score_exp=score_exp),
                                  expected)

    model = make_aie(make_causal_softmax_model(candidates=candidates, score_exp=score_exp),
                     f'causal_softmax_c{candidates}', candidates)
    print(f'C={candidates}: standalone AIE4ML causal softmax logical node resolved')
    if write or x86 or aie:
        simulate(model, {'scores_q': scores_q}, expected, x86=x86, aie=aie)

    if chain:
        qkv_exp = -4
        qkv_q = make_distinct_candidates(candidates, seed=230 + candidates)
        qk_codes = qk_integer_reference(qkv_q, candidates=candidates,
                                        qkv_exp=qkv_exp, score_exp=score_exp)
        chain_expected = integer_reference(qk_codes, score_exp=score_exp)
        chain_model = make_aie(make_qk_causal_softmax_model(
            candidates=candidates, qkv_exp=qkv_exp, score_exp=score_exp,
        ), f'qk_softmax_c{candidates}', candidates, chain=True)
        print(f'C={candidates}: QK -> causal softmax AIE4ML chain resolved')
        if write or x86 or aie:
            simulate(chain_model, {'qkv_q': qkv_q}, chain_expected, x86=x86, aie=aie)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=int, nargs='+', default=[1, 4, 8])
    parser.add_argument('--score-exp', type=int, default=-4)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--x86', action='store_true')
    parser.add_argument('--aie', action='store_true')
    parser.add_argument('--chain', action='store_true')
    args = parser.parse_args()
    for candidates in args.candidates:
        run(candidates, score_exp=args.score_exp, write=args.write,
            x86=args.x86, aie=args.aie, chain=args.chain)


if __name__ == '__main__':
    main()