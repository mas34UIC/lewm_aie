# Four-row conditional block with cached attention

One invocation processes one token for each of four candidates. Two group slots
retain independent K/V state. Sequential prefill and decode use the same path;
this experiment supplies prerecorded inputs, not live autoregressive feedback.
The old `experiments/layer/test_conditional_block.py` remains unchanged.

## Interfaces and arithmetic

Input x, output, LN/modulation/residual/projection boundaries: `[4,192]` int8
2^-4. Runtime gain/shift: `[4,192]` int8 2^-5; gate: int8 2^-6. Gain already
includes 1+scale. Conditioning generation/action embedding is outside this test.
QKV `[4,3072]` and attention values `[4,1024]`: int8 2^-4. MLP hidden:
`[4,2048]` int8 2^-4. Control `[4,2]` raw int32 `[group,reset]`.

Synthetic dense weights are int8 2^-7 with int32 accumulator-scale biases.
ReLU precedes FC1 output quantization; affine has one rounding after multiply
and add. LN epsilon is 2^-8, with constant gamma=1/beta=0. No internal attention
or MLP normalization, dropout, or absolute-position addition. Relative bias
uses the established int32 2^-11 contract, before score shift-7 rounding.
Probabilities are uint8 2^-8; P×V rounds at shift 8.

The ONNX float Q/DQ views lower to existing integer modules. QKV repack uses
candidates=4,tokens=1 and preserves codes while gathering dense feature shards.
Its four-row buffer is 12,288 bytes. Cached QK and P×V consume complete rows;
output projection gathers four candidate rows through compiler staging.

## Stages

`--entry projection`: x is already modulated. Boundaries: qkv, qkv_repacked,
attention_values, attention_projection.

`--entry block`: x enters norm1. Boundaries: norm1, mod_msa, qkv, qkv_repacked,
attention_values, attention_projection, post_attention, norm2, mod_mlp,
mlp_hidden, mlp_projection, layer_output.

All boundaries are prefixes of the same builder. Only necessary graph inputs
are exposed. Reference retains every intermediate; cache attention is also
checked against the independent projected-window oracle at every invocation.
LN reference is mathematical NumPy, not a bit-exact model of AIE invsqrt.
Projection-entry checks require exact codes. Block-entry checks initially allow
one code; any larger discrepancy fails. Do not widen tolerance: run earlier
boundaries to locate the first difference. Saved actual/expected arrays allow
replaying captured mod_msa codes through the projection reference (see the
reference replay test). No claim of trained-model accuracy follows.

## Workloads and fresh builds

ITERS=10. Performance resets group0 once then continues nine times. Regression
warms both groups, evicts, resets/reuses group0, and checks group1 isolation.
Four candidates receive distinct inputs/conditioning. One candidate has both
gates zero in invocation5 to check exact residual bypass.

Build paths are isolated by entry/boundary/workload/simulator under `build/`.
Every --write/--x86/--aie run cleans only its selected generated directory;
path checks prohibit deleting the build root or paths outside it. Reports,
manifest (commit/status/ONNX hash/config/seed), reference traces, and actual
comparisons are saved with unique timestamps under `results/`, outside build.
Both directories are ignored by the repository's existing experiment rules.
Compile/simulation failures leave the build log in the selected build directory.

Output framing derives from generated I/O metadata; completion is the latest
port completion. Seven full-history intervals are reported for performance.
First latency is reset/one-key prefill. Stage costs average all ten invocations;
these are not per-decode response latencies. Regression has no steady throughput
claim. --trace gathers diagnostic events; --no-profile disables profiling.

## VM checks

```bash
uv run --extra onnx python -m unittest experiments.cached_block.test_reference experiments.cached_block.test_frontend experiments.kv_cache.test_reference experiments.kv_cache.test_frontend experiments.kv_cache.test_modules -v
uv run --extra onnx python -m experiments.cached_block.test_cached_block --entry projection --boundary attention_projection --write
uv run --extra onnx python -m experiments.cached_block.test_cached_block --entry block --boundary layer_output --write
```

26 checks pass across reference/frontend/cache suites, including generation of
all 16 prefixes and metadata-based timing. The full prefix-generation test takes
about seven minutes on this VM; it does not run Vitis.

VM generation: projection/attention/output projection resolves to 65 tiles
(best of 64 searched; not proven optimal). Post-attention regression resolves to 74 tiles (best of 15 built). Full block resolves to 115 tiles
(best of 21 built). These are generation results, not Vitis resource validation.

## Workstation gates

First gate:
```bash
uv run --extra onnx python -m experiments.cached_block.test_cached_block --entry projection --boundary attention_projection --workload performance --x86
uv run --extra onnx python -m experiments.cached_block.test_cached_block --entry projection --boundary attention_projection --workload regression --x86
uv run --extra onnx python -m experiments.cached_block.test_cached_block --entry projection --boundary attention_projection --workload performance --aie
uv run --extra onnx python -m experiments.cached_block.test_cached_block --entry projection --boundary attention_projection --workload regression --aie
uv run --extra onnx python -m experiments.cached_block.test_cached_block --entry block --boundary layer_output --workload performance --aie
```
Then repeat those four combinations with `--entry block --boundary post_attention`,
then `--entry block --boundary layer_output`. Stop at the first failing gate;
return first compiler diagnostics or saved reports/comparison summaries. Validate
cache persistence, residual ordering, placement, memory reports and numerical
agreement before interpreting latency. Vitis is not available on the VM.

After full-block validation: persistent autoregression/shared-prefix restore,
one-block CEM, two-block transfer/resource measurement, then six-block fitting
if time permits. Those steps are not implemented here.
