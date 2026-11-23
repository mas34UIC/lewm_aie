"""Map LeWM's first QKV linear layer with AIE4ML and compare integer results.

Run after exporting qkv0_int8_pow2.pt with scalar_quant.py. This experiment
starts at the input to attn.to_qkv and stops at its INT8 output. LayerNorm,
AdaLN and the rest of attention are deliberately outside this graph.

Examples (from the stable-worldmodel working directory):
    uv run lewm_qkv0_aie4ml.py --weights ../../../swm/storage/checkpoints/quantized/lewm_relative/pow2/real/qkv0/int8_pow2.pt --mode x86

Use --mode graph to generate the ONNX file and AIE project without Vitis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch

from aie4ml.frontends.onnx import from_onnx


WEIGHT_NAME = 'predictor.transformer.layers.0.attn.to_qkv.weight'
DEFAULT_PART = 'xilinx_vek280_base'
INPUT_WIDTH = 192
OUTPUT_WIDTH = 3072  # 3 * (16 heads * 64 channels/head)


def load_export(path: Path) -> tuple[np.ndarray, int]:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != 'lewm_int8_pow2_weights_v1':
        raise ValueError('Expected the INT8 export made by scalar_quant.py.')
    entry = payload['weights'][WEIGHT_NAME]
    q = entry['q']
    exponent = int(entry['scale_exp2'])
    if q.dtype != torch.int8 or tuple(q.shape) != (OUTPUT_WIDTH, INPUT_WIDTH):
        raise ValueError(f'Expected INT8 QKV weights [{OUTPUT_WIDTH},{INPUT_WIDTH}], got {q.dtype}, {tuple(q.shape)}')
    if float(entry['scale']) != 2.0 ** exponent:
        raise ValueError('Saved weight scale does not match scale_exp2.')
    return q.cpu().contiguous().numpy(), exponent


def make_onnx(w_out_in: np.ndarray, *, group_size: int, x_exp: int, w_exp: int, y_exp: int) -> onnx.ModelProto:
    """ONNX: int8 x -> DQ, int8 constant W.T -> DQ, MatMul -> Q -> DQ.

    The final DQ makes the ONNX output float for ordinary runtimes. AIE4ML
    maps its quantized predecessor to an INT8 output port. Its raw codes are
    retrieved with predict(..., dequantize_out=False).
    """
    qzero = np.array(0, dtype=np.int8)
    x_scale = np.array(2.0 ** x_exp, dtype=np.float32)
    w_scale = np.array(2.0 ** w_exp, dtype=np.float32)
    y_scale = np.array(2.0 ** y_exp, dtype=np.float32)
    for name, value in [('x', x_scale), ('w', w_scale), ('y', y_scale)]:
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} scale must be a positive finite FP32 power of two.')
    # PyTorch stores [output,input], while ONNX MatMul consumes [input,output].
    w_in_out = np.ascontiguousarray(w_out_in.T)
    initializers = [
        numpy_helper.from_array(qzero, f'{p}_zero') for p in ('x', 'w', 'y')
    ] + [
        numpy_helper.from_array(s, f'{p}_scale')
        for p, s in (('x', x_scale), ('w', w_scale), ('y', y_scale))
    ] + [numpy_helper.from_array(w_in_out, 'W_q')]
    nodes = [
        helper.make_node('DequantizeLinear', ['X_q', 'x_scale', 'x_zero'], ['X'], name='input_dq'),
        helper.make_node('DequantizeLinear', ['W_q', 'w_scale', 'w_zero'], ['W'], name='weight_dq'),
        helper.make_node('MatMul', ['X', 'W'], ['Y'], name='qkv0'),
        helper.make_node('QuantizeLinear', ['Y', 'y_scale', 'y_zero'], ['Y_q'], name='output_q'),
        helper.make_node('DequantizeLinear', ['Y_q', 'y_scale', 'y_zero'], ['Y_float'], name='output_dq'),
    ]
    graph = helper.make_graph(
        nodes, 'lewm_qkv0',
        [helper.make_tensor_value_info('X_q', TensorProto.INT8, [group_size, INPUT_WIDTH])],
        [helper.make_tensor_value_info('Y_float', TensorProto.FLOAT, [group_size, OUTPUT_WIDTH])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model


def integer_reference(x_q: np.ndarray, w_out_in: np.ndarray, *, x_exp: int, w_exp: int, y_exp: int) -> np.ndarray:
    # Accumulator bound: 192 * 128 * 128 < 2^31, so this product fits INT32.
    accum = x_q.astype(np.int32) @ w_out_in.T.astype(np.int32)
    multiplier = float(2.0 ** (x_exp + w_exp - y_exp))
    return np.clip(np.rint(accum.astype(np.float64) * multiplier), -128, 127).astype(np.int8)


def compare_codes(label: str, got: np.ndarray, expected: np.ndarray, *, tolerance: int = 0) -> None:
    got = np.asarray(got)
    if got.shape != expected.shape:
        raise AssertionError(f'{label}: output shape {got.shape}, expected {expected.shape}')
    diff = np.abs(got.astype(np.int16) - expected.astype(np.int16))
    errors = int(np.count_nonzero(diff))
    maxdiff = int(diff.max(initial=0))
    print(f'{label}: max code difference={maxdiff}, mismatched codes={errors}/{diff.size}')
    if maxdiff > tolerance:
        index = tuple(map(int, np.unravel_index(np.argmax(diff), diff.shape)))
        raise AssertionError(f'{label}: at {index}, got {int(got[index])}, expected {int(expected[index])}')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True, help='INT8 export from scalar_quant.py (scope qkv0/qkv/partial).')
    p.add_argument('--project-dir', type=Path, default=Path('proj_lewm_qkv0'))
    p.add_argument('--part', default=DEFAULT_PART)
    p.add_argument('--group-size', type=int, default=16, help='Independent candidate rows per model invocation.')
    p.add_argument('--iterations', type=int, default=3, help='Distinct random input groups for simulation.')
    p.add_argument('--seed', type=int, default=3072)
    p.add_argument('--input-code-limit', type=int, default=16,
                   help='Random INT8 inputs span [-limit,+limit]; use 127 to stress saturation.')
    p.add_argument('--x-exp', type=int, default=-4, help='Input scale is 2**x_exp; synthetic test value.')
    p.add_argument('--y-exp', type=int, default=-6, help='Output scale is 2**y_exp; synthetic test value.')
    p.add_argument('--mode', choices=['graph', 'x86', 'aie'], default='x86',
                   help='graph: ONNX + AIE project; x86: also x86sim; aie: also aiesim.')
    args = p.parse_args()
    if args.group_size < 1 or args.iterations < 1:
        p.error('--group-size and --iterations must be positive')
    if not 1 <= args.input_code_limit <= 127:
        p.error('--input-code-limit must be between 1 and 127')

    w_q, w_exp = load_export(args.weights)
    sx, sw, sy = (2.0 ** e for e in (args.x_exp, w_exp, args.y_exp))
    print(f'QKV0 weights: shape={w_q.shape}, {w_q.nbytes:,} INT8 bytes, scale=2^{w_exp}={sw:g}')
    print(f'X scale=2^{args.x_exp}={sx:g}; Y scale=2^{args.y_exp}={sy:g}')
    rng = np.random.default_rng(args.seed)
    x_q = rng.integers(-args.input_code_limit, args.input_code_limit + 1,
                       (args.iterations, args.group_size, INPUT_WIDTH), dtype=np.int8)
    ref = np.stack([integer_reference(x, w_q, x_exp=args.x_exp, w_exp=w_exp, y_exp=args.y_exp)
                    for x in x_q], axis=0)
    print(f'Reference output: shape={ref.shape}, clipped={(int(np.count_nonzero((ref == -128) | (ref == 127))))}/{ref.size}')

    onnx_model = make_onnx(w_q, group_size=args.group_size, x_exp=args.x_exp, w_exp=w_exp, y_exp=args.y_exp)
    args.project_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.project_dir / 'qkv0.onnx'
    onnx.save(onnx_model, onnx_path)
    print(f'Wrote ONNX graph: {onnx_path}')

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(onnx_model.SerializeToString(), options, providers=['CPUExecutionProvider'])
    ort_values = np.stack([session.run(['Y_float'], {'X_q': x})[0] for x in x_q], axis=0)
    ort_codes = np.rint(ort_values.astype(np.float64) / sy).astype(np.int8)
    compare_codes('ONNX Runtime vs integer reference', ort_codes, ref)

    # The familiar PyTorch linear expression, with the INT8 input/weights
    # reconstructed using their scales. The final quantizer is explicit.
    torch_input = torch.from_numpy(x_q.astype(np.float32)) * sx
    torch_weight = torch.from_numpy(w_q.astype(np.float32)) * sw
    torch_output = torch.nn.functional.linear(torch_input, torch_weight)
    torch_codes = torch.round(torch_output / sy).clamp(-128, 127).to(torch.int8).numpy()
    compare_codes('PyTorch F.linear vs integer reference', torch_codes, ref)

    aie_model = from_onnx(
        onnx_model,
        {'Part': args.part, 'AIEConfig': {'Iterations': args.iterations, 'Optimize': 'resource'},
         'LayerDirectives': {}},
        output_dir=args.project_dir / 'aie_project', project_name='lewm_qkv0',
    )
    aie_model.write()  # Parse ONNX; choose tiles, buffers and placement; emit project.
    print(f'Wrote AIE4ML project: {args.project_dir / "aie_project"}')
    plan = json.loads((args.project_dir / 'aie_project' / 'aie_pipeline.json').read_text())
    for layer in plan['execution']:
        if layer['op_type'] == 'dense':
            cfg = layer['config']
            print(f'AIE4ML dense mapping: {plan["optimizer"]["tiles"]} tiles, '
                  f'parallelism={cfg["parallelism"]}, requantization shift={cfg["shift"]}')
    if args.mode == 'graph':
        return

    aie_model.compile()  # C++ x86 build of AIE4ML kernels; not AIE timing simulation.
    x86_codes = np.asarray(aie_model.predict(
        {'X_q': x_q}, simulator='x86', quantize_in=False, dequantize_out=False
    )).reshape(ref.shape)
    compare_codes('AIE4ML x86sim vs integer reference', x86_codes, ref)
    if args.mode == 'aie':
        aie_model.build('all')  # Requires the user's Vitis/AIE license environment.
        aie_codes = np.asarray(aie_model.predict(
            {'X_q': x_q}, simulator='aie', quantize_in=False, dequantize_out=False,
            aie_profile=False,
        )).reshape(ref.shape)
        compare_codes('AIE4ML aiesim vs integer reference', aie_codes, ref)
        print('AIE4ML AIE simulation agrees with the integer reference for all tested groups.')


if __name__ == '__main__':
    main()