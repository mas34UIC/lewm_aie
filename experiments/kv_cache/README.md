# LeWM KV-cache reference contract

This directory contains the NumPy cache contract plus the standalone
cached-attention ONNX/AIE4ML integration and workstation simulator harness.
The reference module remains independent of ONNX and AIE4ML. Simulator tools
are invoked only when explicitly passing --x86 or --aie to the graph harness.

The current target uses the simplified trained block (ReLU, epsilon 2^-8,
no internal attention/MLP norms) **with relative-position bias**, as clarified
by the user after the November 22 handoff. The old block experiment's
absolute-position assumption does not apply to this cache design. Relative
distance and cache eviction follow
`docs/lewm_software/stable_worldmodel/wm/lewm_relative/module.py`, specifically
`Attention._decode_attn_bias` and `_cache_last`. This boundary starts after
QKV projection, so normalization, modulation, weights, and positional input
processing are not executed here.

## Implementation plan and completion

1. Define the fixed-shape attention arithmetic and state transitions.
2. Implement a cache-free, batched QK oracle for causal prefill and projected
   sliding windows.
3. Implement one-token-per-lane execution with independently resettable group
   slots, chronological eviction, and copied state inspection.
4. Compare every score, probability, and output code during warm-up and long
   decode sequences. Test interleaving, reset/reuse, lane/head/layer isolation,
   bias order, masking, signed ties, saturation, and input validation.
5. Record the contract and exact VM-safe checks for the later AIE boundary.

The reference steps are implemented. ONNX lowering, a persistent-state kernel,
and a multi-invocation simulator harness are now also implemented; their VM
checks pass. Vitis compilation, simulation, and timing validation remain for
the workstation. Shared-prefix restore, whole-block integration, autoregression,
and CEM remain subsequent milestones.

## Inputs, outputs, and scales

Default batch B=4; each lane represents one candidate. `batch` is configurable
when constructing the reference engine, not per invocation. Dimensions other
than B and the number of group slots are deliberately fixed for this prototype.
All zero points are zero; all rounding is nearest, ties to even.

| Item | Layout | Type and scale |
| --- | --- | --- |
| New QKV | `[B,3072]` | int8, 2^-4 |
| Relative bias | `[16,3]`, distance `[self,one-back,two-back]` | int32, 2^-11 |
| Retained K, separately V | `[B,16,2,64]` | int8, 2^-4 |
| Score trace | `[B,16,3]` | int8, 2^-4 |
| Probability trace | `[B,16,3]` | uint8, 2^-8 |
| Output | `[B,1024]`, concatenated heads | int8, 2^-4 |

QKV feature chunks are `[Q:0..1023, K:1024..2047, V:2048..3071]`;
each chunk contains 16 consecutive heads of 64 channels. There is no fourth
token, feature padding, or cross-candidate attention.

The bias quantizer accepts finite real `[16,3]` values and rejects values
whose quantized bias plus a worst-case QK dot could overflow int32. It does
not silently clip learned biases. The tests use synthetic nonzero biases;
trained bias values have not been evaluated.

Score arithmetic is:

```
dot = sum(q_code * k_code)               # complete 64-channel dot
score_code = clip_i8(RNE((dot + bias_code[distance]) / 128))
```

The dot's real scale after attention's 1/8 is 2^-11, matching the bias.
There is no rounding/saturation of the dot before bias addition. Probabilities
use the existing 256-entry Q15 LUT:

```
e = round_even(32768 * exp(-(max_score_code - score_code) / 16))
p_code = min(255, RNE(256 * e / sum_valid(e)))
output_code = clip_i8(RNE(sum_valid(p_code * v_code) / 256))
```

Invalid keys do not enter the maximum, denominator, or value product. A
single valid key produces `[255,0,0]`, not an exactly-one probability. Equal
two- and three-key rows produce `[128,128,0]` and `[85,85,85]`. No post-hoc
normalization forces probability codes to sum to 256. P*V rounds only after
all key contributions have been added.

## State and scheduling semantics

Each `CachedAttention` instance owns one layer's state. Each group slot owns
B fixed candidate lanes, and all lanes in that group advance together.

* `reset(group)` is mandatory before first use and when assigning a fresh
  candidate group to that slot. It clears length, counters, and K/V codes.
* `step(qkv, group=...)` consumes one token for every lane and returns an
  `AttentionStep` containing all three arithmetic boundaries.
* The cache is left-packed and oldest-first. With retained length L, the
  attention keys are `[cached 0..L-1, current]`. Distances are `[L,...,0]`.
* Trace slots `[0:L+1]` are valid; the remainder are zero placeholders.
  `valid_keys` is essential: zero score placeholders are not a causal mask.
* Attention reads old state before committing the update. After output
  computation, retain the newest min(L+1,2) K/V pairs without requantization.
* `inspect(group)` returns copies, so tests and callers cannot alter cache
  storage through the returned arrays. Input arrays are also not retained
  by reference.
* Resetting or advancing one group does not alter any other group or layer.

Empty-cache steps with key counts 1, 2, then 3 implement sequential prefill.
Subsequent steps keep key count 3. Every step emits an ordinary output,
including history warm-up; a later scheduler may discard final predictor
outputs for history tokens but must still forward intermediate block outputs.
There is no separate prefill flag or variable-size data transfer.

The API assumes ordered synchronous calls. It does not detect stale messages
from an earlier use of a slot, support concurrent calls, or enforce epochs.
The future scheduler must drain old work before slot reuse, or introduce
epoch validation. Group IDs are local to a layer; corresponding slots across
layers must be assigned consistently.

Each candidate needs 4096 cache bytes per layer. Four lanes need 16 KiB per
group per layer; multiple in-flight groups multiply that footprint. These are
payload counts, not a proof of legal AIE bank placement.

## Oracle and evidence limits

`window_reference` accepts `[B,T,3072]` already-projected QKV codes. It computes
the batched query/key matrix without consulting the cache engine, then selects
each query's preceding two keys and itself. For T<=3 this is parallel causal
prefill. Integer stateful execution is compared exactly with this independent
matrix/float64-rounding formulation. Both intentionally use the same LUT
definition, while hand-constructed tests pin key arithmetic cases independently.

For T>3 this is a reference over the supplied projected token history. It is
**not** a claim that recomputing a fresh three-token window through a six-layer
transformer equals streaming cached inference; deeper-layer historical token
representations can differ. Likewise, these tests do not validate whole-block
LN/dense arithmetic, trained-model success rate, AIE placement, or latency.

## Planned ONNX/AIE handoff

The later custom cached-attention operation will consume the QKV producer's
existing float ONNX Q/DQ view with underlying int8 `[4,3072]` storage. It must
not append a redundant input DQ. Its output will have int8 `[4,1024]` storage
at 2^-4, exposed through an output Q/DQ pair. A runtime control descriptor
will identify the group and reset/restore request; raw control integers need
explicit importer handling, not activation quantization.

Physical QKV repacking and the internal cache bank layout remain to be
resolved. This reference's chronological arrays specify logical ordering,
not a required physical shift-copy implementation; a ring buffer is valid if
it produces the same traces and retained codes. Score and probability rounding
boundaries must remain even if attention is implemented as one fused kernel.

The first hardware test should run reset/warm-up/decode/interleaving in one
simulator process. Restarting simulation between tokens cannot test persistent
kernel state. The custom operation is now registered; see the implementation details below.

## Modular implementation (default)

Three separate ONNX builders, handlers, registered families, and ADF/C++ kernels:
`cached_qk`, `masked_softmax`, `cached_value_product`. The standalone builder
composes them; `--fused` selects the original scalar baseline. Generation resolves
to 12 tiles (four lanes per stage), with MaxTiles=16.

QKV `[4,3072]` int8 2^-4 fans out to QK and P×V. QK emits scores `[4,48]`
int8 2^-4 and a raw int32 `[4,4]` descriptor `[group,reset,old_count,valid_count]`.
The descriptor fans out to softmax and P×V. Softmax emits `[4,48]` uint8 2^-8;
P×V emits `[4,1024]` int8 2^-4. Relative bias is added before score shift 7;
P×V rounds only after summation at shift 8. Invalid score slots are explicitly
excluded from softmax and their probabilities are zero.

QK owns K history and authoritative lengths; P×V owns V history. Each stateful
lane has a concrete registered 4096-byte array `[group,head,history,channel]`,
pinned to bank 2. Descriptor ordering determines V history selection and reset;
old_count=0 excludes stale bytes without clearing. Total cache payload remains
32 KiB. Input commands are host-validated; invalid device descriptors assert.
Cross-lane consistency remains a caller obligation. No asynchronous epoch protocol.

QK and P×V use AIE vector arithmetic and vector cache copies. Masked softmax and
the existing causal-softmax wrapper share `attention_common/softmax.h`: one Q23
reciprocal division per row, exact quotient correction and nearest-even rounding.
A single valid probability saturates to 255, not 256.

## Ten-invocation workloads

`ITERS=10` controls AIEConfig, inputs and expected outputs together. Seed 731,
nonzero relative biases, exact agreement on all 40,960 output codes. All tokens
run within one simulator process so cache state persists.

- Default `--workload performance`: group 0 reset once, then nine continuations.
  First two calls have 1 and 2 keys; calls 3–10 have 3 keys. Report completion
  times for all calls and seven intervals between full-history outputs.
- `--workload regression`: groups 0/1 reset, both warm up, group 0 evicts,
  group 0 resets, group 1 continues, group 0 resumes. This tests state isolation
  and reuse, not sustained throughput. Longer sequences remain in NumPy tests.

Completion means all four output lanes have completed. This measures prerecorded
QKV pipeline throughput, not a live autoregressive feedback loop. First-output
latency is one-key/reset prefill; ordinary stage profiles average all ten calls.
Average stage cycles are never subtracted from first-invocation latency.
`--trace` collects diagnostic events; the generic timeline currently describes
sample 0, not every decode invocation. Full-history *stage* latency requires
analysis of those returned events; full-history output spacing is reported now.
`--no-profile` disables function profiling; keep profiling for bottleneck diagnosis.
The harness prints predict-call wall time including host/build overhead; the
simulator's own wall-time line remains the simulation-only measurement.

## Checks and commands

VM-safe:

```bash
uv run --extra onnx python -m unittest experiments.kv_cache.test_reference experiments.kv_cache.test_frontend experiments.kv_cache.test_modules -v
uv run --extra onnx python -m experiments.kv_cache.test_cached_attention --write
```

19 tests pass, including both generated modular workloads and host C++ execution
of the shared softmax helper against exact division for all 256×256 score-gap
pairs and each valid count. This does not compile AIE vector intrinsics.

Workstation (Vitis environment), first x86 then AIE:

```bash
uv run --extra onnx python -m experiments.kv_cache.test_cached_attention --x86
uv run --extra onnx python -m experiments.kv_cache.test_cached_attention --x86 --workload regression
uv run --extra onnx python -m experiments.kv_cache.test_cached_attention --aie
uv run --extra onnx python -m experiments.kv_cache.test_cached_attention --aie --workload regression
```

Return first compiler diagnostics on failure; otherwise numerical summaries,
per-stage report, workload timing table and simulator wall-time line. Vitis must
verify vector legality, multi-output/fanout placement, registered arrays, memory
usage, and performance. Build trees stay ignored under `experiments/kv_cache/build/`.

## Measured baseline versus pending modular results

`results.txt` is the original **19-call fused scalar** AIE run: exact 77,824 codes,
120,150 average kernel cycles, 122,779 average output-interval cycles (98.223 µs),
59.682 µs first-output latency, 1740.55 s simulator wall time. It verifies the
concrete array-reference constructor workaround and state persistence. The mixed
workload interval is not a steady decode benchmark.

The new modular kernels have passed VM reference/import/generation checks only.
No successful modular Vitis compile, numerical result or speedup is claimed. Shared-prefix
restore, whole-block integration, trained-model validation, and live feedback are
not implemented by this boundary.

### Modular host-compilation fix

The first workstation x86 build failed while compiling `app.cpp`: inline kernel
constructors exposed AIE arithmetic-mode calls to the host compiler, and the
three generated configurations lacked `CAS_LENGTH`. The source now keeps QK's
state-binding constructor free of mode calls and defaults the softmax constructor.
Cached P×V declares its concrete array-reference constructor in the header and
defines it in the kernel `.cpp`, where it sets convergent-even rounding and
saturation. All three parameter templates emit resolved `CAS_NUM=4` and
`CAS_LENGTH=1`. Registered cache storage and numerical boundaries are unchanged.

All 19 VM checks pass after the fix, including generated-source regressions for
both ten-call workloads. Rerun the x86 commands above after updating workstation
source; the harness regenerates the build tree. Vitis verification is pending.
