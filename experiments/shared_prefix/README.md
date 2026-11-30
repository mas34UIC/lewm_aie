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

## Stage C: full block, no head or feedback

Stage B passed all six workstation runs exactly (40960 codes each). Stage C is
implemented but its workstation gate is pending. Run the paired gate first:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_block --x86 --workload equivalence
uv run --extra onnx python -m experiments.shared_prefix.test_block --aie --workload equivalence
```

Each command runs TWO independent ten-token projects, ordinary prefill then shared
prefix. Each gets a fresh build. Once both simulators pass the paired gate:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_block --x86 --aie --workload replacement
uv run --extra onnx python -m experiments.shared_prefix.test_block --x86 --aie --workload performance
```

Default MaxTiles160, SearchBuilds1. Use --write for generation only. No default
cycle limit; --aie-cycle-limit remains available. Builds run sequentially.

Boundary: x_q and layer_output `[4,192]` int8/2^-4; supplied gains/shifts2^-5,
gates2^-6; control `[4,2]` int32. No prediction head, autoregressive controller,
action embedding or conditioning generation. Both common prefix tokens use common
latent AND conditioning across lanes. Candidate-specific conditioning begins with
the third token. ONNX block builders now accept shared_prefix=False by default.

Paired correspondence (one-based shared invocation -> ordinary invocation):
`1->1, 2->2, 3->3, 4->4, 5->5, 6->8, 7->9, 8->10, 9->3, 10->4`.
Ordinary execution independently prefills two groups, five calls each. Shared
execution saves once, restores each group, then repeats group0's first two
candidate outputs. All latent/conditioning inputs for paired outputs match.

Acceptance has TWO distinct checks: each run stays within max1 code of the
mathematical LayerNorm reference; ALL mapped hardware outputs match EXACTLY
between shared and ordinary execution in the same simulator. A tolerance-only
pass does not satisfy the paired gate. The VM additionally compares every
intermediate reference tensor to an oracle that expands each restore into ordinary
prefill, without using the snapshot API. Replacement retains an active old group
across snapshot replacement before restoring the new version.

The printed Workload project is the parent directory containing `independent/`
and `shared/` (only shared for other workloads). Reanalyze saved captures using:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_block \
  --analyze PATH_TO_WORKLOAD_PARENT --simulator aie
```

For post-packaging compiler aborts, preserve both children. The parent analyze
command requires complete captures for every child. After confirming artifacts,
run `make aiesim AIESIM_FLAGS='--profile --display-run-interval=10000'` inside the
completed child. If the other child was generated but never compiled, compile
that child explicitly before its simulation. Do not regenerate the parent to
recover a completed simulation. Summaries, manifests, expected/intermediate
references, stimulus, output captures, and diagnostics archive under results/.
Available memory/bank/mapping reports are included; full registered-state
occupancy must be inspected separately from heap high-water accounting.

Output timestamps are whole-block prerecorded measurements. Mixed intervals and
whole-run profiles do not isolate snapshot copy cost or measure dependent decode
latency. Do not advance to Stage D before the paired and replacement gates pass.

## Stage D1: complete predictor, prerecorded inputs

Stage C passed all workstation gates when jobs ran sequentially. Stage D1 adds
final affine LayerNorm (epsilon2^-8) and the existing prediction MLP after the block.
The MLP uses folded eval BatchNorm (epsilon1e-5), ReLU, and FC2; no runtime BN.
All block/prefix semantics and the `[4,192]` int8/2^-4 predictor boundary remain.
There is still NO feedback controller or conditioning generation.

Run these commands sequentially; do not overlap full builds/simulations:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_block --boundary predictor --x86 --workload equivalence
uv run --extra onnx python -m experiments.shared_prefix.test_block --boundary predictor --aie --workload equivalence
```

After paired equivalence passes on both simulators:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_block --boundary predictor --x86 --aie --workload replacement
uv run --extra onnx python -m experiments.shared_prefix.test_block --boundary predictor --x86 --aie --workload performance
```

`--boundary block` remains the default Stage C behavior (160-tile budget).
`--boundary predictor` defaults to240 tiles; SearchBuilds1, ITERS10, fresh projects,
10000ns progress, no default cycle cap. Compiler job defaults are unchanged;
sequential workstation runs resolved the earlier killed compiler processes.

The paired schedule/map is unchanged. Each simulator must satisfy BOTH max1 code
versus the mathematical reference and exact mapped shared-vs-independent output
codes. The complete predictor reference also verifies the final norm, hidden
activation, and prediction against independently prefetched block execution.
Do not widen tolerances if the output head amplifies a discrepancy: inspect the
archived intermediate references and use smaller existing boundaries as needed.

Manifests identify the boundary and folded-head metadata. Archives include the raw
head fixture, expected prediction outputs and intermediate reference tensors,
inputs, captures and compiler/resource diagnostics. `--analyze PARENT --simulator aie`
uses the saved boundary/workload (the --boundary flag is unnecessary for analysis).
Saved older Stage C manifests remain supported. The same post-packaging recovery
procedure applies to each generated child project.

D1 timings are prerecorded complete-predictor observations, NOT feedback latency
or isolated prefix copy cost. Stop after this gate for returned results. D2 will
add an explicit two-group seed/feedback schedule while retaining the send-before-read
separator; none of that controller work is included here.

## D2: shared-prefix persistent autoregression

D1 passed on x86/AIE. D2 adds two **sequential** groups, not multiple groups in
flight. Calls 1/2 process common history (reset/save v1); call 3 restores v1 with
seed 2; calls 4–6 feed predictions back. Call 7 restores v1 with seed 2 again;
calls 8–10 feed group 1 predictions back. Six conditioning tensors remain supplied
externally. The controller drains all ten predictions and preserves the AIE
send-before-read separator. No new attention kernels or quantization changes.

Run all commands sequentially on the workstation. First validate the small
controller scheduling gate and return its results before full-predictor builds:

```bash
uv run --extra onnx python -m experiments.autoregression.test_adapters --reseed --tiles 6 --x86
uv run --extra onnx python -m experiments.autoregression.test_adapters --reseed --tiles 6 --aie
```

After that gate passes, run shared feedback, then independent baselines:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_rollout --case shared --x86
uv run --extra onnx python -m experiments.shared_prefix.test_rollout --case shared --aie
uv run --extra onnx python -m experiments.shared_prefix.test_rollout --case group0 --x86 --aie
uv run --extra onnx python -m experiments.shared_prefix.test_rollout --case group1 --x86 --aie
```

Each run creates a fresh project and prints its path; all use ten invocations,
SearchBuilds=1, MaxTiles=240, progress every 10000ns, and no default cycle cap.
Optional `--aie-cycle-limit N` bounds diagnostic simulation only.
Baseline calls 1–6 contain two history tokens and four candidate predictions;
calls 7–10 are additional decode calls excluded from paired comparison.
Compare the resulting **analysis .npz** files (not fixture/reference files), for
each simulator separately:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_rollout --compare SHARED.npz GROUP0.npz GROUP1.npz
```

The comparison requires exact inputs and predictions for shared calls 3–6 and
7–10 versus the respective independent calls 3–6. It prints the group 1
initialization observation difference for AIE captures; one-time shared history
is reported separately. Do not interpret this as isolated snapshot-copy cost.

To reanalyze a preserved project without compilation:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_rollout --analyze PROJECT_PATH --simulator aie
```

Archive contains the fixture, full mathematical reference, manifest with physical
port maps/input hashes/control schedule, raw captures, diagnostics and analyzed
arrays. Replay against captured inputs must remain within one code; autonomous
trajectory drift is separate. Seed injection and feedback copies must be exact.
Within-group timing excludes the call 6→7 group switch. Synthetic fixture checks
do not establish trained-model accuracy. Return small-gate results first.

### D2 group-1 DMA placement recovery

The unconstrained group1 AIE build `1796014896590746285` placed the seven-input
QKV shared buffer at `(37,0)` and attempted the seventh S2MM DMA at invalid
column38. A successful D1 independent graph allocated those inputs across
`(35,1)` and `(36,1)`. Use this opt-in experiment placement for a fresh retry:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_rollout --case group1 --aie --qkv-memory-tile 35 1
```

This pins only `buffer_qkv_raw` to memory-tile address `(35,1,0)` inside its owning `top_graph` constructor, after buffer creation. It preserves double buffering, tiling, connections, fixtures, and kernel
code. The manifest records coordinates and the resulting top_graph.h hash. Defaults
are unchanged; this is a placement workaround awaiting workstation validation,
not a claim that all other DMA/routing constraints will necessarily pass. Do not
retry unchanged if another compiler error appears.

Numerical summaries and analysis NPZs now save before optional resource reporting
and diagnostic archiving. Progress messages identify each phase. Optional failures
are recorded without hiding numerical results; numerical failures still raise.
For fastest recovery from existing captures, skipping optional work:

```bash
uv run --extra onnx python -m experiments.shared_prefix.test_rollout --analyze experiments/shared_prefix/build/prefix_rollout_shared_aie_1795995967627608546 --simulator aie --skip-report --skip-diagnostics
```

This does not compile/simulate. Raw captures are still archived. Placement overrides
are accepted only for newly generated projects, not analysis of saved results.

Placement scope correction: the QKV buffer is private to top_graph. The original
outer-wrapper override failed C++ access checking. The override now lives inside
top_graph, immediately after graph_plan::configure creates its buffers. This
fixes access scope; workstation DMA/routing validation is still pending.
