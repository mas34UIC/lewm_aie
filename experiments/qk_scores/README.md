# LeWM QK-score prototype

## What this implements

For each candidate `c` and head `h`, it reads three rows of the fused int8
QKV output and computes all nine products `Q[c,h,i,:] @ K[c,h,j,:]` for
`i,j=0..2`. Q occupies features `0:1024`; K occupies `1024:2048`; V occupies
`2048:3072`. No scores mix candidates. The kernel divides the accumulated
integer dot product by 8, requantizes once with ties-to-even rounding, and
saturates to int8. It does not yet apply relative positional bias, a causal
mask, or softmax.

The AIE output has shape `[C,144]`, in contiguous `[candidate,head,query,key]`
order. In NumPy use `.reshape(C,16,3,3)` to recover the conventional shape.
The first variant uses one kernel per candidate and three input buffer ports
per kernel, each carrying a single 3072-byte QKV token row. This avoids
allocating a 9216-byte candidate QKV buffer in one bank. Its placement
currently accepts `C=1..8` on the VEK280; use multiple invocations or extend
its placement across columns to handle larger groups.

## Installation into your existing AIE4ML checkout

Copy the **new** files in `src/aie4ml/` to the corresponding paths. Merge the
following two registration additions into your existing files rather than
overwriting them; keep your locally added dynamic-affine imports:

- `src/aie4ml/frontends/onnx/handlers/__init__.py`: add `qk_scores` to its
  `from . import ...` list.
- `src/aie4ml/op_impls/families/__init__.py`: add `qk_scores` to its
  `from . import ...` list and `__all__`.

Copy `experiments/onnx_ops/qk_scores.py` into your existing ops API (or
re-export its builders from your `onnx_ops/__init__.py`).

The isolated graph accepts `qkv_q` as `[3*C,3072]` int8 and adds its input
DQ. In the integrated graph, `qkv_out` is already the floating ONNX output
of the projection QDQ, so call `build_qk_scores_onnx` with
`input_is_quantized=False` and **do not** append another DQ. For example:

```python
value_infos = []
scores_out = build_qk_scores_onnx(
    nodes, initializers, value_infos,
    src=qkv_out, dst='scores', prefix='attn0',
    candidates=4, score_exp=-4,
)
# outputs: [(scores_out, TensorProto.FLOAT, [4, 144])]
```

Your `build_onnx_model` helper must pass `value_info=value_infos` to
`helper.make_graph`, and its `helper.make_model` call must import both the
standard ONNX opset 17 and `helper.make_operatorsetid('lewm', 1)`. The custom
node's output shape cannot be inferred automatically without its explicit
`value_info`. ONNX Runtime cannot execute this custom node; retain the
ordinary Split/Reshape/Transpose/MatMul reference graph for ORT checks.

## Checks

From the AIE4ML checkout root with ONNX, ONNX Runtime and AIE4ML installed:

```bash
python -m experiments.qk_scores.test_qk_scores --candidates 1 4 8 --write
python -m experiments.qk_scores.test_qk_scores --candidates 4 --x86
```

The first command checks ORT against a NumPy integer reference, lowers the
custom op, and emits AIE projects without Vitis. The second also compiles
and runs x86sim and checks exact score codes. The test's default QKV and
score scales are both `2^-4`: the combined `1/8` dot-product scale therefore
requires an output right shift of 7. Later choose the score scale from LeWM
activations, paying attention to the fraction of saturated codes.