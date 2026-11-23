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

WEIGHT_NAME = 'predictor.transformer.layers.0.attn.to_qkv.weight'
WEIGHT_PATH = "../../../../swm/storage/checkpoints/quantized/lewm_relative/pow2/real/qkv0/int8_pow2.pt"
INPUT_WIDTH = 192
OUTPUT_WIDTH = 3072  # 3 * (16 heads * 64 channels/head)

def ref_ln(x_q):
    ''' compute ln in torch, return dq version '''
    x_dq = x_q.astype(np.float32) * SCALE
    x_torch_dq = torch.from_numpy(x_dq)
    torch_ln = torch.nn.LayerNorm(COLS, eps=EPS, elementwise_affine=False)
    y_ref_float = torch_ln(x_torch_dq).numpy()
    y_ref_q = np.clip(np.rint(y_ref_float / SCALE), -128, 127).astype(np.int8)
    y_ref_dq = y_ref_q * SCALE
    return y_ref_dq

def qkv_reference(x_q: np.ndarray, w_out_in: np.ndarray, x_exp: int, w_exp: int, y_exp: int) -> np.ndarray:
    # Accumulator bound: 192 * 128 * 128 < 2^31, so this product fits INT32.
    accum = x_q.astype(np.int32) @ w_out_in.T.astype(np.int32)
    multiplier = float(2.0 ** (x_exp + w_exp - y_exp))
    return np.clip(np.rint(accum.astype(np.float64) * multiplier), -128, 127).astype(np.int8)

def quantize(value, scale):
        return np.clip(
            np.rint(value / scale), -128, 127
        ).astype(np.int8)

def test_ort_vs_reference(onnx_model, w_out_in, w_exp, y_exp, display: bool = True, seed: int = 23):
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
    x_exp = -4
    y_ref_q = qkv_reference(y_ref_q, w_out_in, x_exp, w_exp, y_exp)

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

    if display:
        ops.code_print_helper("ORT vs TORCH/NUMPY REFERENCE", y_ort_q, y_ref_q)

    return x_q, g_q, b_q, y_ort_q, y_ort

def main():

    X86SIM = True
    AIESIM = True
    COMPARE_OUTPUTS = True and X86SIM
    REPORT = True

    ln_input = "x_dq"
    prefix_ln = "dynamic_ln"
    ln_out = f"Y_{prefix_ln}_out"
    prefix_qkv = "qkv0"
    qkv_out = f"{prefix_qkv}_out"

    nodes = []
    initializers = []
    affine_scales = {'g_scale': G_SCALE, 'b_scale': B_SCALE, 'y_scale': Y_SCALE}
    affine_inputs = {"G_q": "g_q", "B_q": "b_q"}

    ops.dq(nodes, initializers, scale=2**-4, src="x_q", dst=ln_input, prefix="x")

    ops.build_dynamic_ln_onnx(nodes, initializers, inputs=affine_inputs, affine_scales=affine_scales, ln_scale=2**-4, 
                              ln_input=ln_input, dst=ln_out, prefix_ln=prefix_ln, cols=COLS
                              )

    w_out_in, w_exp = ops.load_export_qkv(WEIGHT_PATH, WEIGHT_NAME, OUTPUT_WIDTH, INPUT_WIDTH)

    y_exp = -4
    ops.build_qkv_onnx(nodes, initializers, w_out_in, w_exp, y_exp, ln_out, qkv_out, "qkv0")

    inputs = [("x_q", TensorProto.INT8, [ROWS, COLS]),
              ("g_q", TensorProto.INT8, [ROWS, COLS]),
              ("b_q", TensorProto.INT8, [ROWS, COLS]),
              ]
    outputs = [(qkv_out, TensorProto.FLOAT, [ROWS, OUTPUT_WIDTH])]

    onnx_ln_qkv0_model = ops.build_onnx_model("test_ln_qkv0", nodes, inputs, outputs, initializers, [])

    # test onnx model vs torch ref
    x_q, g_q, b_q, onnx_codes, qkv_ort = test_ort_vs_reference(onnx_ln_qkv0_model, w_out_in, w_exp, y_exp, display=False)

    nodes, initializers, value_infos = [], [], []

    CANDIDATES, TOKENS, HEADS, HEAD_DIM = 4, 3, 16, 64
    score_exp = -4
    qkv_exp = -4

    # scores_out_name = ops.build_qk_scores_onnx(nodes, initializers, value_infos, src=qkv_out, dst="qk_scores", prefix="attn0",
    #                                                candidates=CANDIDATES, tokens=TOKENS, heads=HEADS, head_dim=HEAD_DIM, score_exp=score_exp,
    #                                                )

    # inputs = [(qkv_out, TensorProto.FLOAT, [ROWS, 3*HEADS*HEAD_DIM])]
    # outputs = [(scores_out_name, TensorProto.FLOAT,[CANDIDATES, 144])]

    # onnx_qk_model = ops.build_onnx_model("lewm_qk_scores", nodes, inputs, outputs, initializers, value_infos)

    onnx_qk_model_test = ops.make_ort_reference_model2(candidates=CANDIDATES, qkv_exp=qkv_exp, score_exp=score_exp)

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(
        onnx_qk_model_test.SerializeToString(),
        options,
        providers=["CPUExecutionProvider"],
    )

    q_flat, k_flat, _ = np.split(qkv_ort, 3, axis=-1)
    q = q_flat.reshape(CANDIDATES, TOKENS, HEADS, HEAD_DIM)
    k = k_flat.reshape(CANDIDATES, TOKENS, HEADS, HEAD_DIM)

    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    scores_ref = q @ k.transpose(0, 1, 3, 2)

    multiplier = float(2.0 ** (2 * qkv_exp - 3 - score_exp))
    scores_ref = np.clip(np.rint(scores_ref.astype(np.float64) * multiplier), -128, 127).astype(np.int8)
    scores_ref = scores_ref.reshape(CANDIDATES, 144)

    scores_dq = session.run(['scores'], {'qkv_q': qkv_ort})[0]
    scores_ort = np.rint(scores_dq.reshape(CANDIDATES, 144) / float(2.0**score_exp)).astype(np.int8)
    np.testing.assert_array_equal(scores_ort, scores_ref)


    return

    AIECONFIG = {
                "Iterations": 10,
                "Optimize": "throughput",
                "MaxTiles": 100,
                }

    DIRECTIVES = {}

    aie_model = ops.build_aie_model(onnx_model, AIECONFIG, DIRECTIVES, dir="test_ln_qkv0")

    # write aie model
    aie_model.write()

    if X86SIM:
        aie_model.compile()  # AIE4ML's x86com target; creates Work_x86

        y_x86_sim = np.asarray(aie_model.predict({'x_q': x_q, 'g_q': g_q, 'b_q': b_q}, simulator='x86', quantize_in=False, dequantize_out=False)).reshape(ITERS, ROWS, OUTPUT_WIDTH)

        ops.code_print_helper("X86SIM vs ORT OUTPUT", y_x86_sim[0], onnx_codes)

    if AIESIM:
        aie_model.build() # run before aiesim

        y_aie_sim = aie_model.predict({'x_q': x_q, 'g_q': g_q, 'b_q': b_q}, simulator="aie", quantize_in=False, dequantize_out=False, aie_profile=True).reshape(ITERS, ROWS, OUTPUT_WIDTH)

        if COMPARE_OUTPUTS:
            ops.code_print_helper("X86SIM vs ORT OUTPUT", y_x86_sim[0, :, :], onnx_codes)
            ops.code_print_helper("X86SIM vs AIESIM OUTPUT", y_aie_sim[0, :, :], y_x86_sim[0, :, :])

        if REPORT:
            print(aie_model.report())


if __name__ == "__main__":
    main()