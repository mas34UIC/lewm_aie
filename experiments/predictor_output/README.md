# Final LayerNorm and prediction MLP

This is the outer `LeWM.pred_proj`, not the predictor's identity input/output
projections. Apply once after the last conditional block:

```
[4,192] → affine LayerNorm (eps=2^-8)
        → Linear 192→2048 → evaluation BatchNorm (eps=1e-5) → ReLU
        → Linear 2048→192 → predicted embedding
```

BatchNorm is folded offline into FC1 using its learned affine parameters and
fixed running statistics, before quantization:
`a=gamma/sqrt(var+1e-5); W'=a[:,None]*W; b'=a*(b-mean)+beta`.
No runtime BatchNorm kernel or extra rounding boundary is introduced. There is
no reason to replace its epsilon for hardware arithmetic. Final LN has learned
gamma/beta constants, not the block's unit/zero affine parameters.

All activation boundaries use signed int8 scale 2^-4: input/final_norm/output
[4,192], prediction_hidden [4,2048]. These are provisional prototype scales.
Each folded dense weight tensor uses the smallest power-of-two scale covering
max(abs(W))/127; all-zero weights use exponent0. Bias is int32 at input×weight
scale. Unsupported shifts, nonfinite values, invalid variance/shapes, and int32
accumulator bounds are rejected. LayerNorm parameter packing is validated by
AIE4ML during generation. LN arithmetic is reused unchanged.

## Parameters and reference

Default seed884 fixture includes nontrivial LN affine values, negative BN gamma,
nonzero linear biases and running statistics. `--parameters FILE.npz` accepts
floating parameters before folding, with exactly these keys (PyTorch weight order):

| Keys | Shape |
|---|---|
| ln_gamma, ln_beta | [192] |
| fc1_weight | [2048,192] |
| fc1_bias, bn_gamma, bn_beta, bn_mean, bn_var | [2048] |
| fc2_weight | [192,2048] |
| fc2_bias | [192] |

No checkpoint-specific extraction or trained-model accuracy claim is included.
BatchNorm uses stored running statistics; do not update them from the four
candidates. The reference compares unfolded/folded floating calculations, then
uses integer dense/ReLU arithmetic at the graph's quantization boundaries.
Final LN is mathematical, not a bit-exact model of AIE invsqrt/parameter packing.
Use captured `final_norm` codes with `reference.mlp_from_norm()` to isolate any
hardware discrepancy: the downstream integer MLP should agree exactly for
identical normalized codes.

## Harness

`--entry head` takes prerecorded block-output codes; `--entry integrated` appends
the head to the existing cached block. Boundaries: final_norm, prediction_hidden,
prediction_output. `--workload performance|regression` controls the integrated
cache schedule; head-only stimulus is stateless and the same for either label.
ITERS=10. Head stimulus includes constant positive/negative/zero rows and int8
extremes. Integrated inputs use the validated cache workloads.

Build directories under build/ are isolated by entry/boundary/workload/simulator
and guarded cleanup refreshes the selected directory on each run. Timestamped
reports, parameter/input/reference/comparison NPZ files and JSON manifests are
stored outside build/ in results/. Both directories are ignored by Git.
The default search budget is160 tiles head-only and240 integrated, SearchBuilds64;
`--search-builds 1` is available for a quick feasibility check, not an optimization
claim. `--trace` and `--no-profile` have the existing meanings.

Checks allow at most one code versus the mathematical LN reference; larger
errors fail, never silently increase tolerance. Diagnose final_norm first and
replay its captured codes through the MLP. Output activation saturation counts
are saved in the manifest. Timings are prerecorded-input results, not feedback
latencies. Conditioning generation/autoregression/shared-prefix remain deferred.

## VM checks and workstation gates

```bash
uv run --extra onnx python -m unittest experiments.predictor_output.test_reference experiments.predictor_output.test_frontend -v
uv run --extra onnx python -m experiments.predictor_output.test_predictor_output --entry head --boundary prediction_output --write
uv run --extra onnx python -m experiments.predictor_output.test_predictor_output --entry integrated --boundary prediction_output --write
```

On the workstation, first final LayerNorm:

```bash
uv run --extra onnx python -m experiments.predictor_output.test_predictor_output --entry head --boundary final_norm --x86
uv run --extra onnx python -m experiments.predictor_output.test_predictor_output --entry head --boundary final_norm --aie
```

Then repeat with `--boundary prediction_output`. After those pass, run:

```bash
uv run --extra onnx python -m experiments.predictor_output.test_predictor_output --entry integrated --boundary prediction_output --workload performance --x86
uv run --extra onnx python -m experiments.predictor_output.test_predictor_output --entry integrated --boundary prediction_output --workload regression --x86
uv run --extra onnx python -m experiments.predictor_output.test_predictor_output --entry integrated --boundary prediction_output --workload performance --aie
uv run --extra onnx python -m experiments.predictor_output.test_predictor_output --entry integrated --boundary prediction_output --workload regression --aie
```

Use prediction_hidden only if needed. Return compiler errors or numerical/stage/
resource summaries. No Vitis was run on the VM. Seven focused tests and 23 existing reference/cache checks pass,
including exact ORT-to-reference agreement on the tested head inputs and
head-only generation at1/49/81 tiles with a one-design search. Integrated
block+head generation also passed at198 tiles under240 budget with SearchBuilds1.
This is feasibility only, not a Vitis result or optimized resource estimate.
Implementation and next actions are recorded in docs/current_state.md.
