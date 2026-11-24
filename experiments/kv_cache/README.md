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

## Run on the VM or workstation

From the repository root, with NumPy installed:

```bash
python3 -m unittest experiments.kv_cache.test_reference -v
```

Use the project's uv environment, including its declared ONNX extras:

```bash
uv sync --extra onnx
uv run --extra onnx python -m unittest experiments.kv_cache.test_reference experiments.kv_cache.test_frontend -v
uv run --extra onnx python -m experiments.kv_cache.test_cached_attention --write
```

Validation on this VM: 15 tests passed; the standalone graph resolves and emits
on four AIE tiles. Generation is not Vitis compilation or proof of bank/legal
kernel placement. Generated projects live under ignored `experiments/kv_cache/build/`.
The earlier temporary NumPy environment is no longer required.

## Implemented graph and kernel

`LeWMCachedAttention` has QKV and control inputs and one attention output.
QKV/output use the table above. Bias is a compile-time 48-element int32 node
attribute in head/distance order. The importer rejects incompatible scales,
shapes, raw-control types, and bias ranges. The integrated builder accepts an
existing QDQ view; the standalone builder adds its input DQ.

Control is raw int32 `[4,2]`, columns `[group, reset_before_this_token]`.
Group and reset are each 0 or 1. All lanes receive the same command. Every
new group must first be reset; a reset invocation also processes its supplied
new token. The Python harness validates the complete command sequence before
simulation. Each kernel bounds-checks its own command and requires reset;
invalid commands assert and, if assertions are disabled, emit zeros without
accessing invalid cache storage. There is no status output or epoch protocol.
Cross-lane agreement is a caller obligation, checked by the harness.

Four lane kernels each own an 8192-byte registered mutable array reference:
`[group=2][K/V=2][head=16][history=2][channel=64]`. ADF constrains this array to
bank 2. Length and initialized flags are kernel members, independent per lane
and per graph instance. Control is a single buffer in bank 1; QKV and outputs
use the existing neighboring ping/pong convention. Cache reads finish before
append/eviction; no cache bytes pass through PLIO each step. Total retained
cache payload is 32 KiB across the four kernels.

The scalar C++ implementation prioritizes correctness. It preserves integer
score rounding after bias, LUT probabilities, and one final P*V rounding.
No speedup or program-memory fit is claimed before Vitis validation. Internal
score/probability traces are available in Python; the hardware ABI currently
exposes only attention values. The `stateful` metadata records semantics;
this is a custom stateful operator, not an ORT-executable standard ONNX graph.

The 19-invocation stimulus uses seed 731, nonzero relative biases, both groups,
repeated eviction, and reset/reuse of group zero while group one continues.
Each Python result is also checked against the cache-free window oracle.
Simulator output is reshaped to `[19,4,1024]` and all 77,824 codes must match
exactly. A simulator is launched once for the whole sequence, preserving state.
Calling the x86 and AIE commands separately creates fresh state for each run.

## Workstation commands and evidence to return

From the repository root inside the installed Vitis environment:

```bash
uv run --extra onnx python -m experiments.kv_cache.test_cached_attention --x86
uv run --extra onnx python -m experiments.kv_cache.test_cached_attention --aie
```

Run x86 first. Return the first compiler diagnostic if either build fails;
otherwise return both code-difference summaries and the AIE report. In
particular, verify registered-array bank placement, persistent state across
invocations, program/stack usage, and output interval. The AIE4ML four-tile
result does not validate those Vitis properties. Neither simulation has been
run on this VM. Shared-prefix snapshots and live autoregressive feedback are
not part of this standalone boundary.

### Vitis 2026.1.1 constructor-wrapper fix

The first workstation x86 compile (`log`, November 24) failed in generated
`app_kernels.cpp`: all four constructor wrappers used `dummyRef<void>()`,
which cannot form a reference to void. The failure occurred before simulation.
The source now gives the registered cache array and constructor a concrete
`int8_t (&)[8192]` type, guarded by a configuration static assertion. Graph
construction supplies zero initial values with `std::vector<int8_t>`, following
UG1603 v2026.1, C++ Kernel Class Support, pages 248–250. ADF owns the resulting
per-kernel arrays; the existing `param[0]` bank-2 constraint remains.

Python generation regressions check this constructor handoff, and all 15
reference/frontend tests pass. This does not replace a workstation recompile.
Rerun the same `--x86` command after updating source: the harness calls
`write()` before compilation, so it refreshes generated kernel files itself.
