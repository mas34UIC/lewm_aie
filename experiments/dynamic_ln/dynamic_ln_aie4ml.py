import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from aie4ml.frontends.onnx import from_onnx

import aie4ml.onnx_ops as ops

import torch

ITERS, ROWS, COLS = 10, 12, 192
EPS = 2.0**-8
SCALE = np.array(2**-4, dtype=np.float32)

X_SCALE = np.float32(2.0**-4)
G_SCALE = np.float32(2.0**-5)
B_SCALE = np.float32(2.0**-4)
Y_SCALE = np.float32(2.0**-4)


def qdq(nodes: list, 
        initializers: list, 
        scale: float, 
        src: str, 
        dst: str, 
        prefix: str) -> None:
    """Append the Q->DQ pair that pins `src`'s quantization intent, producing `dst`."""
    initializers.append(numpy_helper.from_array(np.asarray(scale, dtype=np.float32), name=f'{prefix}_scale'))
    initializers.append(numpy_helper.from_array(np.array(0, dtype=np.int8), name=f'{prefix}_zp'))
    q = f'{prefix}_q'
    nodes.append(helper.make_node('QuantizeLinear', [src, f'{prefix}_scale', f'{prefix}_zp'], [q], name=q))
    nodes.append(
        helper.make_node('DequantizeLinear', [q, f'{prefix}_scale', f'{prefix}_zp'], [dst], name=f'{prefix}_dq')
    )

def dq(nodes: list, 
       initializers: list, 
       scale: float, 
       src: str, 
       dst: str, 
       prefix: str) -> None:
    """Append the DQ that lifts an int8 input into the float domain the ops declare."""
    initializers.append(numpy_helper.from_array(np.asarray(scale, dtype=np.float32), name=f'{prefix}_scale'))
    initializers.append(numpy_helper.from_array(np.array(0, dtype=np.int8), name=f'{prefix}_zp'))
    nodes.append(
        helper.make_node('DequantizeLinear', [src, f'{prefix}_scale', f'{prefix}_zp'], [dst], name=f'{prefix}_dq')
    )

def build_layernorm_onnx(nodes: list = [], 
                         initializers: list = [], 
                         scale: float = 0, 
                         ln_input: str = "", 
                         prefix_ln: str = ""):
    # add LN constant gamma=1 and beta=0
    initializers.extend([numpy_helper.from_array(np.ones(COLS).astype(np.float32), name=f"W_{prefix_ln}"),
                         numpy_helper.from_array(np.zeros(COLS).astype(np.float32), name=f"B_{prefix_ln}"),
                         ])

    y_float = f"Y_{prefix_ln}_float"
    y_out = f"Y_{prefix_ln}_dq"

    nodes.append(helper.make_node(
        "LayerNormalization", 
        inputs=[ln_input, f"W_{prefix_ln}", f"B_{prefix_ln}"], 
        outputs=[y_float],
        epsilon=EPS, 
        name=prefix_ln
        ))

    qdq(nodes, initializers, scale, src=y_float, dst=y_out, prefix=f"y_{prefix_ln}")

    return y_out


def build_dynamic_affine_onnx(nodes: list = [], 
                              initializers: list = [], 
                              inputs: dict = {}, 
                              scales: dict = {}, 
                              prefix_affine: str = "", 
                              dst: str = ""):

    x = inputs["X"]  # Already produced by LayerNorm's Q→DQ pair.

    g = f"G_{prefix_affine}"
    b = f"B_{prefix_affine}"
    product = f"Product_{prefix_affine}"
    y_float = f"Y_{prefix_affine}_float"

    dq(nodes, initializers, scales["g_scale"], inputs["G_q"], g, f"{prefix_affine}_G")
    dq(nodes, initializers, scales["b_scale"], inputs["B_q"], b, f"{prefix_affine}_B")

    nodes.extend([helper.make_node('Mul', [x, g], [product], name=f'dynamic_affine_mul_{prefix_affine}'),
                  helper.make_node('Add', [product, b], [y_float], name=f'dynamic_affine_add_{prefix_affine}'),
                  ])

    qdq(nodes, initializers, scales['y_scale'], src=y_float, dst=dst, prefix=f"{prefix_affine}_Y")


def build_dynamic_ln_onnx(nodes: list = [], 
                     initializers: list = [], 
                     inputs: dict = {}, 
                     affine_scales: dict = {}, 
                     ln_scale: float = 0, 
                     ln_input: str = "", 
                     dst: str = "", 
                     prefix_ln: str = ""):

    ln_out = build_layernorm_onnx(nodes=nodes, initializers=initializers, scale=ln_scale, ln_input=ln_input, prefix_ln=prefix_ln)

    build_dynamic_affine_onnx(
        nodes, initializers,
        inputs={"X": ln_out, "G_q": inputs["G_q"], "B_q": inputs["B_q"]},
        scales=affine_scales,
        prefix_affine=f"{prefix_ln}_affine",
        dst=dst,
    )


def build_onnx_model(name: str, 
                     nodes, 
                     inputs, 
                     outputs, 
                     initializers, 
                     opset: int = 17):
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

def build_aie_model(onnx_model, directives: dict, dir: str):
    # AIE MODEL
    DEFAULT_PART = 'xilinx_vek280_base'

    aie_model = from_onnx(
        onnx_model,
        {'Part': DEFAULT_PART, 
        "AIEConfig": {
                "Iterations": ITERS,
                "Optimize": "throughput",
                "MaxTiles": 10,
                },
         'LayerDirectives': directives,
        },
        output_dir=dir,
        project_name=dir,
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

def test_ort_vs_reference(onnx_model, seed: int = 23):
    rng = np.random.default_rng(seed)

    def quantize(value, scale):
        return np.clip(
            np.rint(value / scale), -128, 127
        ).astype(np.int8)

    # Synthetic runtime inputs. Gain and bias vary by row and feature.
    x_q = quantize(
        rng.normal(0.0, 1.0, (ROWS, COLS)).astype(np.float32),
        X_SCALE,
    )
    g_q = quantize(
        rng.normal(1.0, 0.2, (ROWS, COLS)).astype(np.float32),
        G_SCALE,
    )
    b_q = quantize(
        rng.normal(0.0, 0.1, (ROWS, COLS)).astype(np.float32),
        B_SCALE,
    )

    # Reference: input DQ → LN → LN Q/DQ → affine → output Q.
    # ref_ln() already includes the LN output's Q/DQ boundary.
    ln_dq = ref_ln(x_q)
    g_dq = g_q.astype(np.float32) * G_SCALE
    b_dq = b_q.astype(np.float32) * B_SCALE
    y_ref_float = ln_dq * g_dq + b_dq
    y_ref_q = quantize(y_ref_float, Y_SCALE)

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(
        onnx_model.SerializeToString(),
        options,
        providers=["CPUExecutionProvider"],
    )

    output_name = onnx_model.graph.output[0].name
    y_ort = session.run(
        [output_name],
        {"x_q": x_q, "g_q": g_q, "b_q": b_q},
    )[0]

    # The graph output is float after its final DQ. Recover its int8 codes.
    y_ort_q = np.rint(
        y_ort.astype(np.float64) / float(Y_SCALE)
    ).astype(np.int8)

    code_print_helper("ORT vs TORCH/NUMPY REFERENCE", y_ort_q, y_ref_q)

    return x_q, g_q, b_q, y_ort_q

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
    REPORT = True

    ln_input = "x_dq"
    prefix_ln = "test_dynamic_ln"

    nodes = []
    initializers = []
    affine_scales = {'g_scale': G_SCALE, 'b_scale': B_SCALE, 'y_scale': Y_SCALE}
    affine_inputs = {"G_q": "g_q", "B_q": "b_q"}

    dq(nodes=nodes, initializers=initializers, scale=2**-4, src="x_q", dst=ln_input, prefix="x")

    #build_dynamic_ln_onnx(nodes=nodes, initializers=initializers, inputs=affine_inputs, 
    #                 affine_scales=affine_scales, ln_scale=2**-4, ln_input=ln_input, dst=f"Y_{prefix_ln}_out", prefix_ln=prefix_ln)

    ops.build_dynamic_ln_onnx(nodes=nodes, initializers=initializers, inputs=affine_inputs, 
                     affine_scales=affine_scales, ln_scale=2**-4, ln_input=ln_input, dst=f"Y_{prefix_ln}_out", prefix_ln=prefix_ln, cols=COLS)

    inputs = [("x_q", TensorProto.INT8, [ROWS, COLS]),
              ("g_q", TensorProto.INT8, [ROWS, COLS]),
              ("b_q", TensorProto.INT8, [ROWS, COLS]),
              ]
    outputs = [(f"Y_{prefix_ln}_out", TensorProto.FLOAT, [ROWS, COLS])]

    onnx_model = build_onnx_model("test_dynamic_ln", nodes=nodes, inputs=inputs, outputs=outputs, initializers=initializers)

    # test onnx model vs torch ref
    x_q, g_q, b_q, onnx_codes = test_ort_vs_reference(onnx_model)

    LN_DIRECTIVES = {
        "test_dynamic_ln": {  # Must match the ONNX LayerNormalization node's name
            "layout": "tiled",
            "microtiling": {"microtile_m": 4, "microtile_n": 8},
        }
    }

    aie_model = build_aie_model(onnx_model=onnx_model, directives=LN_DIRECTIVES, dir="test_dynamic_ln")

    # write aie model
    aie_model.write()

    if X86SIM:
        aie_model.compile()  # AIE4ML's x86com target; creates Work_x86

        y_x86_sim = np.asarray(aie_model.predict({'x_q': x_q, 'g_q': g_q, 'b_q': b_q}, simulator='x86', quantize_in=False, dequantize_out=False)).reshape(ITERS, ROWS, COLS)

        code_print_helper("X86SIM vs ORT OUTPUT", y_x86_sim[0], onnx_codes)

    if AIESIM:
        aie_model.build() # run before aiesim

        y_aie_sim = aie_model.predict({'x_q': x_q, 'g_q': g_q, 'b_q': b_q}, simulator="aie", quantize_in=False, dequantize_out=False, aie_profile=True).reshape(ITERS, ROWS, COLS)

        if COMPARE_OUTPUTS:
            code_print_helper("X86SIM vs ORT OUTPUT", y_x86_sim[0, :, :], onnx_codes)
            code_print_helper("X86SIM vs AIESIM OUTPUT", y_aie_sim[0, :, :], y_x86_sim[0, :, :])

        if REPORT:
            print(aie_model.report())


if __name__ == "__main__":
    main()
