"""Validate a three-runtime-input, elementwise dynamic affine ONNX graph.

    uv run --with numpy --with onnx --with onnxruntime dynamic_affine_onnx.py

Every row represents an independent candidate/token position. X, G, and B
are all runtime inputs with their own fixed, power-of-two quantization scales.
G already includes the `1 +` term for adaLN, so this graph also represents
gated residual addition: Y = X * G + B. There is only one output quantizer;
the product is *not* quantized between Mul and Add.

This experiment requires NumPy, ONNX, and ONNX Runtime, but not AIE4ML or Vitis.
It saves dynamic_affine.onnx in the current directory by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from aie4ml.frontends.onnx import from_onnx


ROWS, COLS = 12, 192

# Provisional synthetic scales: the three input scales are deliberately distinct.
# The G and B values themselves vary by row *and* feature; only their scales are fixed.
X_SCALE = np.float32(2.0**-4)
G_SCALE = np.float32(2.0**-5)
B_SCALE = np.float32(2.0**-4)
Y_SCALE = np.float32(2.0**-4)


def quantize(values: np.ndarray, scale: np.float32, dtype: np.dtype) -> np.ndarray:
    """ONNX's symmetric Q rule: nearest-even rounding, then saturation."""
    limits = np.iinfo(dtype)
    return np.clip(np.rint(values / float(scale)), limits.min, limits.max).astype(dtype)


def build_model() -> onnx.ModelProto:
    initializers = []
    for prefix, scale, zero_dtype in (
        ('x', X_SCALE, np.int8),
        ('g', G_SCALE, np.int8),
        ('b', B_SCALE, np.int8),
        ('y', Y_SCALE, np.int8),
    ):
        initializers.append(numpy_helper.from_array(np.asarray(scale, dtype=np.float32), f'{prefix}_scale'))
        initializers.append(numpy_helper.from_array(np.array(0, dtype=zero_dtype), f'{prefix}_zero'))

    nodes = [
        helper.make_node('DequantizeLinear', ['X_q', 'x_scale', 'x_zero'], ['X'], name='x_dq'),
        helper.make_node('DequantizeLinear', ['G_q', 'g_scale', 'g_zero'], ['G'], name='g_dq'),
        helper.make_node('DequantizeLinear', ['B_q', 'b_scale', 'b_zero'], ['B'], name='b_dq'),
        helper.make_node('Mul', ['X', 'G'], ['Product'], name='dynamic_affine_mul_0'),
        helper.make_node('Add', ['Product', 'B'], ['Y_float'], name='dynamic_affine_add_0'),
        helper.make_node('QuantizeLinear', ['Y_float', 'y_scale', 'y_zero'], ['Y_q'], name='y_q'),
        helper.make_node('DequantizeLinear', ['Y_q', 'y_scale', 'y_zero'], ['Y'], name='y_dq'),
    ]
    graph = helper.make_graph(
        nodes,
        'lewm_dynamic_affine',
        [
            helper.make_tensor_value_info('X_q', TensorProto.INT8, [ROWS, COLS]),
            helper.make_tensor_value_info('G_q', TensorProto.INT8, [ROWS, COLS]),
            helper.make_tensor_value_info('B_q', TensorProto.INT8, [ROWS, COLS]),
        ],
        [helper.make_tensor_value_info('Y', TensorProto.FLOAT, [ROWS, COLS])],
        initializer=initializers,
    )
    # Opset 21 is needed for INT16 DequantizeLinear inputs (opset 17 rejects them).
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model

def build_aie_model(onnx_model, name, directives: dict = {}):
    # AIE MODEL
    DEFAULT_PART = 'xilinx_vek280_base'

    aie_model = from_onnx(
        onnx_model,
        {'Part': DEFAULT_PART, 
        "AIEConfig": {
                "Iterations": 1,
                "Optimize": "throughput",
                "MaxTiles": 10,
                },
         'LayerDirectives': directives,
        },
        output_dir=name,
        project_name=name,
    )

    return aie_model

def check_ir(aie_model):
    graph = aie_model.context.ir.logical

    print("Graph inputs:", graph.input_tensor_names)
    print("Graph outputs:", graph.output_tensor_names)

    for node in graph.nodes:
        print(f"\nNode: {node.name}")
        print(f"  op_type: {node.op_type}")
        print(f"  roles:   {node.roles}")

        for tensor in node.inputs:
            print(
                f"  input:  {tensor.name}, shape={tensor.shape}, "
                f"precision={tensor.precision}, role={node.roles.get(tensor.name)}"
            )

        for tensor in node.outputs:
            print(
                f"  output: {tensor.name}, shape={tensor.shape}, "
                f"precision={tensor.precision}"
            )

    affine_nodes = [n for n in graph.nodes if n.op_type == "dynamic_affine"]
    assert len(affine_nodes) == 1
    assert len(affine_nodes[0].inputs) == 3
    assert len(affine_nodes[0].outputs) == 1
    assert set(affine_nodes[0].roles.values()) == {"x", "gain", "shift"}

    graph.verify()
    print("\nDynamic affine logical IR is structurally valid.")

def make_inputs(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Independent candidate/token rows; no shared or broadcast modulation.
    x = rng.normal(0.0, 1.0, (ROWS, COLS))
    g = rng.normal(1.0, 0.20, (ROWS, COLS))
    b = rng.normal(0.0, 0.12, (ROWS, COLS))

    # Known-answer features exercise identity, zero/negative gain, and clipping.
    x[0, :4] = [1.0, -1.0, 0.5, -0.5]
    g[0, :4] = 1.0
    b[0, :4] = 0.0
    g[1, :4] = 0.0
    g[2, :4] = -1.0
    x[3, 0], g[3, 0], b[3, 0] = 7.0, 3.0, 0.0  # Output saturates to +127.
    x[3, 1], g[3, 1], b[3, 1] = -7.0, 3.0, 0.0  # Output saturates to -128.

    return (
        quantize(x, X_SCALE, np.dtype(np.int8)),
        quantize(g, G_SCALE, np.dtype(np.int8)),
        quantize(b, B_SCALE, np.dtype(np.int8)),
    )


def numpy_reference(x_q: np.ndarray, g_q: np.ndarray, b_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize the ACTUAL integer inputs, multiply/add, quantize once."""
    x = x_q.astype(np.float64) * float(X_SCALE)
    g = g_q.astype(np.float64) * float(G_SCALE)
    b = b_q.astype(np.float64) * float(B_SCALE)
    y_q = quantize(x * g + b, Y_SCALE, np.dtype(np.int8))
    return y_q, y_q.astype(np.float32) * Y_SCALE


def report_codes(label: str, actual: np.ndarray, expected: np.ndarray) -> None:
    delta = actual.astype(np.int16) - expected.astype(np.int16)
    mismatched = int(np.count_nonzero(delta))
    print(f'{label}: max code difference={int(np.max(np.abs(delta)))}, '
          f'mismatches={mismatched}/{delta.size}')
    if mismatched:
        where = np.argwhere(delta != 0)[:8]
        for row, col in where:
            print(f'  [{row},{col}]: ORT={int(actual[row, col])}, '
                  f'NumPy={int(expected[row, col])}, delta={int(delta[row, col])}')
        raise AssertionError(f'{label} disagreed with the quantized NumPy reference')

def code_print_helper(msg, y_out, ref_out):
    delta = y_out.astype(np.int16) - ref_out.astype(np.int16)
    values, counts = np.unique(delta, return_counts=True)
    print("\n", "-"*10, msg, "-"*10, "\n")
    print("max code difference:", np.max(np.abs(delta)))
    print("mismatched values:", np.count_nonzero(delta), "/", delta.size)
    print("code differences:", dict(zip(values.tolist(), counts.tolist())))
    print("\n", "-"*40, "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--onnx-path', type=Path, default=Path('dynamic_affine.onnx'))
    args = parser.parse_args()

    x_q, g_q, b_q = make_inputs(args.seed)
    y_ref_q, y_ref = numpy_reference(x_q, g_q, b_q)
    # Make the intentional non-broadcast behavior visible in the test output.
    # print(f'input shapes: X_q={x_q.shape}, G_q={g_q.shape}, B_q={b_q.shape}')
    # print(f'scales: X=2^-4, G=2^-8, B=2^-7, Y=2^-4; '
    #       f'output saturation codes={int(np.count_nonzero((y_ref_q == -128) | (y_ref_q == 127)))}')

    model = build_model()
    # args.onnx_path.parent.mkdir(parents=True, exist_ok=True)
    # onnx.save(model, args.onnx_path)
    # print(f'ONNX graph: {args.onnx_path}')

    ''' compute ort output '''
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])
    y_ort = session.run(['Y'], {'X_q': x_q, 'G_q': g_q, 'B_q': b_q})[0]
    assert y_ort.shape == (ROWS, COLS)
    # The graph output is after Q->DQ, so every value lies on the Y_SCALE grid.
    y_ort_q = np.rint(y_ort.astype(np.float64) / float(Y_SCALE)).astype(np.int8)

    ''' ort vs numpy '''
    # report_codes('ONNX Runtime vs NumPy', y_ort_q, y_ref_q)
    # max_float_error = float(np.max(np.abs(y_ort.astype(np.float64) - y_ref.astype(np.float64))))
    # print(f'ONNX Runtime vs NumPy: max dequantized error={max_float_error:g}')
    # np.testing.assert_array_equal(y_ort, y_ref)
    # print('PASS: row-specific dynamic affine agrees after one output quantization.')


    ''' test aie4ml implementation '''

    CHECK_IR = False
    X86SIM = False
    AIESIM = False
    COMPARE_OUTPUTS = True and X86SIM
    REPORT = True

    # build aie model from onnx
    DIRECTIVES = {}
    aie_model = build_aie_model(model, name="test_dynamic_affine", directives=DIRECTIVES)

    if CHECK_IR:
        check_ir(aie_model=aie_model)

    # write aie model
    aie_model.write()

    if X86SIM:
        aie_model.compile() 
        y_x86_sim = np.asarray(aie_model.predict({'X_q': x_q, 'G_q': g_q, 'B_q': b_q}, simulator='x86', quantize_in=False, dequantize_out=False)).reshape(ROWS, COLS)
        onnx_codes = y_ort_q
        code_print_helper("X86SIM vs ORT OUTPUT", y_x86_sim, onnx_codes)

    if AIESIM:
        aie_model.build()
        y_aie_sim = aie_model.predict({"X_q": x_q, 'G_q': g_q, 'B_q': b_q}, simulator="aie", quantize_in=False, dequantize_out=False, aie_profile=True)

        if COMPARE_OUTPUTS:
            code_print_helper("X86SIM vs AIESIM", y_x86_sim, y_aie_sim)

        if REPORT:
            print(aie_model.report())



if __name__ == '__main__':
    main()