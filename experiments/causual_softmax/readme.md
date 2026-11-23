# LeWM three-token causal softmax prototype

This bundle is an addition to the previously installed `qk_scores` AIE4ML
extension. Copy its `src/` and `experiments/` trees into the AIE4ML checkout.
Merge the two `__init__.py` import-line changes with any local registrations.

## Numerical contract

- Input: one `[C,144]` tensor of signed int8 score codes, laid out as
  `[candidate, head=16, query=3, key=3]`. The input scale is `2**score_exp`.
  QK has *already* applied the attention `1/8` scaling.
- Valid keys satisfy `key <= query`. Future keys have output code 0 and are
  never used in the maximum or the denominator.
- Convert each valid code difference `max_code - code` to an exponential using
  a generated 256-entry unsigned Q15 lookup table. Sum with uint32.
- Output: uint8 probabilities at scale `2**-8` with nearest-even division and
  saturation to 255. Query zero outputs `[255,0,0]` for each head. Dividing
  the output codes by 256 gives their real-valued interpretation.

## Run

```sh
uv run python -m experiments.causal_softmax.test_causal_softmax --candidates 1 4 8 --write
uv run python -m experiments.causal_softmax.test_causal_softmax --candidates 4 --x86
uv run python -m experiments.causal_softmax.test_causal_softmax --candidates 4 --x86 --aie --chain
```

The custom `lewm::LeWMCausalSoftmax` ONNX graph runs through `from_onnx`, not
ONNX Runtime. The separate ORT graph uses standard `Where(-inf)` and `Softmax`
for a floating-point comparison. The integer LUT reference is the exact-code
comparison for x86sim and aiesim. `--chain` adds the existing QK operation and
tests the handoff. Vitis and its license are needed for `--x86` and `--aie`.

ONNX model output is dequantized float; simulator calls use
`dequantize_out=False` to compare the underlying uint8 codes. A probability
code of 255 represents 255/256, not exactly one; this is the chosen uint8 Q8
contract, which can be revisited with the later probability-times-V kernel.

Only `src/aie4ml/frontends/onnx/handlers/__init__.py` and
`src/aie4ml/op_impls/families/__init__.py` are edits to pre-existing files.
The other paths in the bundle are new. The original QK kernel remains intact.