"""Exercise candidate isolation, ONNX numerics, and the AIE4ML QK lowering.

    python -m experiments.qk_scores.test_qk_scores --candidates 1 4 8
    python -m experiments.qk_scores.test_qk_scores --candidates 4 --write
    python -m experiments.qk_scores.test_qk_scores --candidates 4 --x86

--write resolves/places/emits the AIE graph without Vitis. --x86 additionally
compiles and runs Vitis x86sim; it requires your AIE toolchain environment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.qk_scores import make_ort_reference_model, make_qk_scores_model


def integer_reference(qkv: np.ndarray, *, candidates: int, qkv_exp: int, score_exp: int) -> np.ndarray:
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


def run(candidates: int, *, qkv_exp: int, score_exp: int, write: bool, x86: bool) -> None:
    qkv_q = make_distinct_candidates(candidates, seed=230 + candidates)
    expected = integer_reference(qkv_q, candidates=candidates, qkv_exp=qkv_exp, score_exp=score_exp)
    ort_model = make_ort_reference_model(candidates=candidates, qkv_exp=qkv_exp, score_exp=score_exp)
    session = ort.InferenceSession(ort_model.SerializeToString(), providers=['CPUExecutionProvider'])
    scores_dq = session.run(['scores'], {'qkv_q': qkv_q})[0]
    scores_ort = np.rint(scores_dq.reshape(candidates, 144) / float(2.0**score_exp)).astype(np.int8)
    np.testing.assert_array_equal(scores_ort, expected)
    print(f'C={candidates}: ORT / integer reference agree on all {expected.size} score codes')

    ITERS = 10

    aie_onnx = make_qk_scores_model(candidates=candidates, qkv_exp=qkv_exp, score_exp=score_exp)
    name = f'qk_scores_c{candidates}'
    aie_model = from_onnx(
        aie_onnx,
        {'Part': 'xilinx_vek280_base', 'AIEConfig': {
            'Iterations': ITERS, 'Optimize': 'throughput', 'MaxTiles': max(10, candidates),
        }, 'LayerDirectives': {}},
        output_dir=str(Path('experiments/qk_scores') / name), project_name=name,
    )
    node = aie_model.context.ir.logical.nodes[0]
    assert node.op_type == 'qk_scores'
    assert node.inputs[0].shape == (3 * candidates, 3072)
    assert node.outputs[0].shape == (candidates, 144)
    print(f'C={candidates}: AIE4ML logical QK node and QDQ precisions resolved')

    if write or x86:
        aie_model.write()
        print(f'C={candidates}: AIE project emitted')
    if x86:
        aie_model.compile()
        aie_model.build()
        actual = np.asarray(aie_model.predict(
            {'qkv_q': qkv_q}, simulator='aie', quantize_in=False, dequantize_out=False, aie_profile=True
        )).reshape(ITERS, candidates, 144)[0]
        delta = actual.astype(np.int16) - expected.astype(np.int16)
        print(f'C={candidates}: aie max code diff={np.max(np.abs(delta))}, '
              f'mismatches={np.count_nonzero(delta)}/{delta.size}')
        np.testing.assert_array_equal(actual, expected)

        print(aie_model.report())




def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=int, nargs='+', default=[1, 4, 8])
    parser.add_argument('--qkv-exp', type=int, default=-4)
    parser.add_argument('--score-exp', type=int, default=-4)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--x86', action='store_true')
    args = parser.parse_args()
    for candidates in args.candidates:
        run(candidates, qkv_exp=args.qkv_exp, score_exp=args.score_exp,
            write=args.write, x86=args.x86)


if __name__ == '__main__':
    main()