'''

WORKING NUMERICAL IMPLEMENTATION

ISSUE: poor cc/iter. 16x192 is ~1k cc/iter slower than 16x256. Needs optimization.

'''
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from aie4ml.frontends.onnx import from_onnx

import torch

ROWS, COLS = 16, 256
# ROWS, COLS = 64, 256
SCALE = np.array(2**-4, dtype=np.float32)
ZERO = np.array(0, dtype=np.int8)
EPS = 2.0**-8
# EPS = 1e-6

def qdq(nodes: list, src: str, dst: str, prefix: str) -> None:
    """Append the Q->DQ pair that pins `src`'s quantization intent, producing `dst`."""
    q = f'{prefix}_q'
    nodes.append(helper.make_node('QuantizeLinear', [src, f'{prefix}_scale', f'{prefix}_zp'], [q], name=q))
    nodes.append(
        helper.make_node('DequantizeLinear', [q, f'{prefix}_scale', f'{prefix}_zp'], [dst], name=f'{prefix}_dq')
    )

def dq(nodes: list, src: str, dst: str, prefix: str) -> None:
    """Append the DQ that lifts an int8 input into the float domain the ops declare."""
    nodes.append(
        helper.make_node('DequantizeLinear', [src, f'{prefix}_scale', f'{prefix}_zp'], [dst], name=f'{prefix}_dq')
    )

def _layernorm(nodes, src, out, prefix, gamma='gamma', beta='beta'):
    nodes.append(helper.make_node('LayerNormalization', [src, gamma, beta], [f'{prefix}_ln'], name=prefix, epsilon=EPS))
    qdq(nodes, f'{prefix}_ln', out, f'{prefix}')

def make_model(name: str, *, nodes, inputs, outputs, initializers, opset: int = 17):
    """A checked model from built nodes. `inputs`/`outputs` are (name, dtype, shape) triples."""

    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, t, s) for n, t, s in outputs],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', opset)], ir_version=9)
    onnx.checker.check_model(model)
    return model


def build_onnx_model_explicit():
    ''' build the onnx graph to test ln '''

    initializers = [
        numpy_helper.from_array(np.ones(COLS).astype(np.float32), name="W"),
        numpy_helper.from_array(np.zeros(COLS).astype(np.float32), name="B"),
        numpy_helper.from_array(SCALE, name="x_scale"),
        numpy_helper.from_array(ZERO, name="x_zero"),
        numpy_helper.from_array(SCALE, name="y_scale"),
        numpy_helper.from_array(ZERO, name="y_zero"),
    ]

    nodes = [
        helper.make_node("DequantizeLinear", inputs=['X_q', 'x_scale', "x_zero"], outputs=['X']),

        helper.make_node("LayerNormalization", inputs=["X", "W", "B"], outputs=["Y_float"],
        epsilon=EPS, name="ln"),

        helper.make_node("QuantizeLinear", inputs=["Y_float", "y_scale", "y_zero"], outputs=["Y_q"]),

        helper.make_node("DequantizeLinear", inputs=['Y_q', 'y_scale', "y_zero"], outputs=['Y']),
    ]

    graph = helper.make_graph(
        nodes, 
        'ln_test', 
        [helper.make_tensor_value_info('X_q', TensorProto.INT8, [ROWS, COLS])], # input
        [helper.make_tensor_value_info('Y', TensorProto.FLOAT, [ROWS, COLS])],   # output
        initializer=initializers,
        )

    onnx_model = helper.make_model(graph)
    onnx.checker.check_model(onnx_model)

    return onnx_model

def build_onnx_model_using_helpers(input: str = 'X_q', output: str = 'Y'):
    ''' not done '''
    nodes = []

    initializers = [
        numpy_helper.from_array(np.ones(COLS).astype(np.float32), name="W"),
        numpy_helper.from_array(np.zeros(COLS).astype(np.float32), name="B"),
        numpy_helper.from_array(SCALE, name="x_scale"),
        numpy_helper.from_array(ZERO, name="x_zp"),
        numpy_helper.from_array(SCALE, name="y_ln_scale"),
        numpy_helper.from_array(ZERO, name="y_ln_zp"),
    ]

    dq(nodes=nodes, src=input, dst='x_dq', prefix='x')

    _layernorm(nodes=nodes, src='x_dq', out=output, prefix='y_ln', gamma='W', beta='B')

    onnx_model = make_model(
        name='ln_test_helpers', 
        nodes=nodes, 
        inputs=[(input, TensorProto.INT8, [ROWS, COLS])],
        outputs=[(output, TensorProto.FLOAT, [ROWS, COLS])],
        initializers=initializers,
        )

    return onnx_model

def build_aie_model(onnx_model, directives: dict = {}):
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
        output_dir="test_ln_aie",
        project_name="test_ln_aie",
    )

    return aie_model

def ref_ln(x_q):
    ''' compute ln in torch, return dq version '''
    x_dq = x_q.astype(np.float32) * SCALE
    x_torch_dq = torch.from_numpy(x_dq)
    torch_ln = torch.nn.LayerNorm(COLS, eps=EPS, elementwise_affine=False)
    y_ref_float = torch_ln(x_torch_dq).numpy()
    y_ref_q = np.clip(np.rint(y_ref_float / SCALE), -128, 127).astype(np.int8)
    y_ref_dq = y_ref_q * SCALE
    return y_ref_dq

def onnx_ln(onnx_model, input: str, x_q, output: str):
    ''' compute ln using ort and onnx graph '''
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC  # the graph's own QDQ arithmetic
    session = ort.InferenceSession(onnx_model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    y_onnx = dict(zip([o.name for o in session.get_outputs()], session.run([output], {input: x_q})))
    return y_onnx

def compare_onnx_ref(y_onnx, y_ref_dq):
    print("\n", "-"*10, "TORCH REF vs ORT OUTPUT", "-"*10, "\n")
    for name, ref in y_onnx.items():
        print(f"{name}: max abs diff = {float(np.max(np.abs(np.asarray(y_onnx[name]) - y_ref_dq)))}")
    print("\n", "-"*40, "\n")

def code_print_helper(msg, y_out, ref_out):
    delta = y_out.astype(np.int16) - ref_out.astype(np.int16)
    values, counts = np.unique(delta, return_counts=True)
    print("\n", "-"*10, msg, "-"*10, "\n")
    print("max code difference:", np.max(np.abs(delta)))
    print("mismatched values:", np.count_nonzero(delta), "/", delta.size)
    print("code differences:", dict(zip(values.tolist(), counts.tolist())))
    print("\n", "-"*40, "\n")


def main():

    X86SIM = False
    AIESIM = False
    COMPARE_OUTPUTS = True and X86SIM
    REPORT = False

    # test tensors
    x = np.random.randn(ROWS, COLS).astype(np.float32)
    x_q = np.clip(np.rint(x / SCALE), -128, 127).astype(np.int8)

    # build onnx model
    onnx_model = build_onnx_model_explicit()
    #onnx_model = build_onnx_model_using_helpers(input='X_q', output='Y')

    # compare ref and ort
    y_ref_dq = ref_ln(x_q)
    y_onnx = onnx_ln(onnx_model, input='X_q', x_q=x_q, output='Y')
    compare_onnx_ref(y_onnx, y_ref_dq)

    # build aie model from onnx
    LN_DIRECTIVES = {
        "ln": {  # Must match the ONNX LayerNormalization node's name
            "layout": "tiled",
            "microtiling": {"microtile_m": 4, "microtile_n": 8},
            "parallelism": {"cas_num": 1, "cas_length": 1},
        }
    }
    aie_model = build_aie_model(onnx_model, directives=LN_DIRECTIVES)

    # write updated aie model
    aie_model.write()

    if X86SIM:
        aie_model.compile()  # AIE4ML's x86com target; creates Work_x86

        y_x86_sim = np.asarray(aie_model.predict({'X_q': x_q}, simulator='x86', quantize_in=False, dequantize_out=False)).reshape(ROWS, COLS)

        onnx_codes = np.rint(y_onnx["Y"] / SCALE).astype(np.int8)

        code_print_helper("X86SIM vs ORT OUTPUT", y_x86_sim, onnx_codes)

    if AIESIM:
        aie_model.build() # run before aiesim

        y_aie_sim = aie_model.predict({"X_q": x_q}, simulator="aie", quantize_in=False, dequantize_out=False, aie_profile=True)

        if COMPARE_OUTPUTS:
            code_print_helper("X86SIM vs AIESIM OUTPUT", y_aie_sim, y_x86_sim)

        if REPORT:
            print(aie_model.report())


if __name__ == "__main__":
    main()