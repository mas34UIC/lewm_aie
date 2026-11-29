# Shared-prefix gate A: numerical semantics

Run on the VM (no Vitis):

```bash
uv run --extra onnx python -m unittest experiments.shared_prefix.test_reference experiments.kv_cache.test_reference -v
```

`SharedPrefixAttention` subclasses the unchanged integer cached-attention oracle.
There are two private group slots and four candidate lanes by default. Supply
QKV `[4,3072]` int8 at 2^-4 after projection/repack; outputs remain `[4,1024]`
int8 at 2^-4. Scores/probabilities, relative bias, rounding, and chronological
oldest-first K/V order are inherited without modification.

1. Reset a scratch group and process the two common history tokens.
2. `save_prefix(group, version)` copies K and V only when exactly two tokens are
   resident and all lanes have identical K/V. Prefix length/step metadata is two.
3. `restore_prefix(group, version)` replaces the selected group's private cache,
   activates it, and resets its length/steps to two. Do NOT reset again before
   its candidate-specific third token. Restore performs no attention evaluation.
4. Decode normally. Reset/decode of any group cannot alter the prefix snapshot.

One current prefix exists per layer instance. Versions are positive signed-int32
integers, strictly increasing on replacement, without wraparound. Missing/stale
restores and invalid saves fail before mutation. Replacement leaves previously
initialized groups valid with their existing private state. Inspection returns
copies. A restored prefix may be republished under a higher version while it
still contains exactly two tokens.

The compact snapshot stores one lane's `[16,2,64]` K and V arrays (4096 bytes total),
then broadcasts on restore. This is logical payload, not measured hardware memory:
per-lane physical replication, alignment, metadata and K/V-module placement remain
Stage B design decisions. Group caches are still separate. A single prefix is
valid only for one common history/conditioning and unchanged model parameters;
use a new engine after model/bias changes. Candidate-specific third-token K/V
must never be included in the snapshot.

Tests compare every score, probability and output code to independent prefill
and the separate sliding-window oracle, including interleaved groups, repeated
restore, synthetic autoregressive QKV, version replacement, invalid commands,
copy isolation and group reset. Synthetic feedback is not a trained-model test.

No ONNX operation, AIE command encoding, or kernel change is introduced here.
Next: Stage B modular cached-attention save/restore boundary (x86 then AIE),
Stage C full block without head/feedback, Stage D head then persistent feedback.
Only then implement multiple groups in flight. Each hardware correctness harness
must use ten token invocations with matching controls/captures; count explicit
save/restore transactions separately if the selected protocol requires them.

## Stage B: modular cached-attention benchmark

Implemented, **workstation validation pending**. Run sequentially:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_attention --x86 --workload regression
uv run --extra onnx python -m experiments.shared_prefix.test_attention --aie --workload regression
uv run --extra onnx python -m experiments.shared_prefix.test_attention --x86 --aie --workload replacement
uv run --extra onnx python -m experiments.shared_prefix.test_attention --x86 --aie --workload performance
```

Regression covers construction, restore into both slots, decode, repeated restore,
reset of one group, and version replacement. Replacement specifically decodes an
old active group after the snapshot changes, then restores the new version.
Performance uses reset, save-after-token2, restore-before-token3, then seven decode
calls. All workloads have exactly10 token invocations and require exact40960 output
codes. Host preflight uses both the prefix reference and independent window oracle.
Every run uses a fresh build; summaries/captures/diagnostics and stimulus/manifest
are archived in results. No full block, output head or autoregression is present.

`--write` only generates. `--aie-cycle-limit N` is optional; default progress is
10000ns with no cycle cap. `--analyze BUILD --simulator aie` rechecks saved captures
without compiling. Keep original build directories for artifact recovery. For a
post-packaging compiler cleanup abort, inspect artifacts before manually running
`make aiesim AIESIM_FLAGS='--profile --display-run-interval=10000'` in that build,
then use --analyze. A successful process exit alone never passes the gate.

### Wire/ONNX contract and physical memory

`make_cached_attention_model(bias, shared_prefix=True)` opts in. QK and value-product
nodes carry `shared_prefix=1`; softmax is unchanged. Existing callers default to
false. QKV remains `[4,3072]` int8/2^-4; control `[4,2]` raw int32. Control columns:
`[group, command]`, identical across all four lanes:

- 0: ordinary token; 1: reset-before-token (legacy compatible).
- `4*version+2`: save AFTER this token, which must be token2 of a reset group.
- `4*version+3`: restore BEFORE processing this candidate-specific token.

Wire versions are1..536870911 (29 bits), narrower than the reference API's positive
int32 domain. No wraparound. Both cache modules verify their own current version.
QK descriptor stays `[4,4]`: `[group,command,old_length,valid_keys]`; softmax uses
only valid_keys and the descriptor fans out to value product. Each module updates
its snapshot in token order. There is no cross-module commit acknowledgment or
asynchronous command support. All commands consume QKV and produce one output;
there are no separate command-only invocations to drain or synchronize.

K and V snapshot storage is replicated per lane: 2048 bytes each, eight kernels,
16384 bytes added. Each lane's registered state grows4096->6144 bytes when enabled;
legacy snapshot allocation stays off. Snapshot metadata is additional. This avoids
cross-lane transfer kernels; it is not the compact4096B single-lane storage used by
the Python reference. Remote memory reports are still required. Host preflight
checks common prefix K/V across lanes; individual AIE lanes cannot verify that
cross-lane invariant. Invalid commands fail host validation before compilation;
kernel assertions are defensive, not a recoverable hardware error/status protocol.

Save/restore costs are fused with token attention. Reported per-invocation output
spacing and whole-run kernel profiles do NOT isolate copy cycles or initialization
response latency. Performance decode spacing excludes the restore-to-next interval;
regression timings stay labeled mixed. Exact standalone copy-cost profiling and
full-block prefix initialization latency are not claimed by this boundary test.
Do not advance to Stage C until x86/AIE outputs and memory reports pass.
