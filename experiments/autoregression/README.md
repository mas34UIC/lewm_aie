# Persistent autoregression — milestone 1

Small dense boundary only; full predictor and shared prefix are deferred until
workstation x86/AIE validation passes. No Vitis is run on the VM.

Each invocation is `[4,32]` int8 at scale `2^-4`. A standard ONNX dense layer
implements a signed cyclic feature permutation (weight codes ±64 at `2^-6`).
It remains an actual AIE4ML dense kernel, with exact changing, nonsaturating
reference outputs. Ten calls: three seed inputs and seven feedback inputs.

The acyclic ONNX graph is wrapped in an opt-in cyclic ADF graph. A controller
stores the three seeds as generated constants, emits a complete input before
reading feedback, and drains the tenth output. Predictions remain on-array.
AIE compilation uses `chess_separator_scheduler(1)` between the send and receive
loops (UG1603 v2026.1, Scheduling Separator, pp.96–97). This prevents a blocking
feedback read from being scheduled with the last input write. It is guarded by
`__AIENGINE__`, following the repository's target-only scheduler convention.
One int8 input/output stream pair fits the AIE-ML core interface. Frames move
as eight 16-element vectors, preserving codes without conversion. The declared
stream element type matches the dense int8 buffers (ADF rejects int32 streams
even when those words contain packed int8 values). Multicast branches
observe controller inputs and dense outputs. They may add backpressure: this
is an instrumented feedback benchmark, not an uninstrumented latency claim.

The wrapper explicitly accepts only one unpadded input/output port with the
above shape and scale. Multiport gather/scatter belongs to milestone 2. The
controller is compiler-placed outside the dense operation's pinned tile;
check actual compiler mapping/resources, since AIE4ML's one-tile logical
estimate covers only the dense layer. No cache or conditioning exists here.

VM checks:

```bash
uv run --extra onnx python -m unittest experiments.autoregression.test_reference -v
uv run --extra onnx python -m experiments.autoregression.test_autoregression --write
```

Workstation gates, in order:

```bash
uv run --extra onnx python -m experiments.autoregression.test_autoregression --x86
uv run --extra onnx python -m experiments.autoregression.test_autoregression --aie --aie-cycle-limit 100000
```

Each command creates a fresh build tree and archives manifests/reference arrays
under `results/`; successful simulations also save captures, actual arrays, and
a text summary. Preserve the build/compiler logs if compilation fails. Transfer
the summaries and captures back to the VM. Do not proceed to milestone 2 until
both simulations terminate and all four exact checks pass.

Reanalyze a completed build without compiling or simulating (also recovers runs
whose old timing parser failed after simulation):

```bash
uv run --extra onnx python -m experiments.autoregression.test_autoregression --analyze experiments/autoregression/build/dense_aie_1795639327827927628
```

This defaults to AIE captures; add `--simulator x86` for x86. It reads the existing
files and saves a new analysis summary/NPZ under `results/`, without modifying
the build. It compares against this milestone's fixed seed1901 reference.

AIE runs default to a 100,000-cycle diagnostic limit (80 us at 1.25 GHz), not
a wall-clock timeout. Increase `--aie-cycle-limit` only if returned evidence
justifies it. A zero simulator exit status at the limit is not a pass: both
captures must contain ten complete frames and pass the numerical checks.
Partial captures are archived before frame validation; the original simulator
log remains in the generated build tree.

Both captures contain 128 signed int8 values per invocation; the harness rejects
incorrect counts or out-of-range values before conversion. Timing groups both
captures by 128 values and reports observation completion timestamps and seven
feedback prediction spacings. Their difference is an observation-boundary
proxy, not kernel-only latency. Simulator wall time is reported separately.
The controller does not emit TLAST. Experiment timing therefore uses element
counts, not TLAST boundaries; optional DMA TLAST markers do not change framing.
Multicast routing, cycle startup/draining and compiler placement remain workstation
checks. Int8 vector stream reads/writes follow local UG1603 v2026.1 Chapter 9;
the tools-flow guide UG1076 is v2026.2. Workstation tools are 2026.1.1, so
compilation remains the compatibility gate.

`AIEConfig.Feedback` is an experimental opt-in dictionary with `HistoryTokens=3`
and 384 signed int8 `SeedCodes` in frame/row/feature order (three `[4,32]` frames).
This replaces the erroneous packed `SeedWords` interface. Generated constants require a rebuild
when seeds change. The regular `predict()` method rejects this mode; the harness
launches one simulator and parses observations explicitly. Default graphs retain
the existing PLIO driver. This is intentionally not a general interactive API.

## Milestone 2A: layout-driven 192-feature feedback

`test_adapters` wraps a `[4,192]` signed cyclic dense permutation at int8
scale `2^-4`. The three seeds are compiled constants; seven subsequent inputs
come from hardware outputs. It does not integrate the cached block yet.

The feedback configuration accepts `InputTensor` and `OutputTensor` names
(required when the corresponding logical boundary is ambiguous), and optional
`ForceAdapters`. Physical input replicas are supported; output shards must cover
the logical tensor exactly once. Transfer padding is zero-filled on scatter and
ignored on gather. Ordinary inputs retain PLIO connections. Current supported
feedback shapes are `[4,32]` and `[4,192]`, with matching signed int8 scale `2^-4`.

The controller broadcasts a full frame to one buffered scatter kernel per input
port. Each scatter sends its physical shard. A gather kernel acquires the output
shard buffers, reconstructs a complete frame, and sends it to the controller.
These adapters are generated by `aie4ml.feedback.write_feedback_sources` under
`src/kernels/rollout_adapters/` in each build; do not edit generated copies.
The controller retains its scheduling separator and one stream input/output pair.
The single-port milestone 1 path remains direct by default.

Two VM-generated dense layouts are deliberately exercised: budget 6 produces
one input shard and six output shards; budget 12 produces two input shards and
six output shards. Wrapper kernels add 3 and 4 kernels respectively, outside
those dense budgets. Actual placement, routing, memory allocation, and timing
remain workstation checks; kernel counts are not measured occupied tile counts.
Gather stack is explicitly provisioned at 4096 bytes. Adapters emit contiguous aligned vector copies and scalar fragment fallbacks;
their latency is included in observations. No runtime index lookup tables remain.

VM checks:

```bash
uv run --extra onnx python -m unittest experiments.autoregression.test_reference experiments.autoregression.test_adapter_reference experiments.autoregression.test_adapter_optimization -v
uv run --extra onnx python -m experiments.autoregression.test_adapters --write --tiles 6
uv run --extra onnx python -m experiments.autoregression.test_adapters --write --tiles 12
```

Workstation gates (stop on any failure):

```bash
uv run --extra onnx python -m experiments.autoregression.test_adapters --x86 --tiles 6
uv run --extra onnx python -m experiments.autoregression.test_adapters --aie --tiles 6
uv run --extra onnx python -m experiments.autoregression.test_adapters --x86 --tiles 12
uv run --extra onnx python -m experiments.autoregression.test_adapters --aie --tiles 12
```

The adapter harness has **no default cycle limit**. It prints simulated-time
progress every 10,000 ns (`--display-run-interval-ns`; use 0 to disable).
An explicit `--aie-cycle-limit N` caps a diagnostic rerun, not wall time.
Optional `--hang-detect-time-ns N` forwards the all-active-core stall detector;
omit it to retain simulator defaults, or use -1 to disable that detector.
Neither progress timestamps nor hang detection measure completed invocations. Require all four exact
checks, complete ten-frame captures, and termination. Simulation exit alone is
insufficient. The manifest archives physical maps, seed/transform identity,
commit, dirty status and graph hash. Build trees are unique. Captures and results
are archived outside them. Preserve compiler mapping/resource reports for review.

Reanalyze without Vitis using:

```bash
uv run --extra onnx python -m experiments.autoregression.test_adapters --analyze BUILD_DIRECTORY --simulator aie
```

Input timestamps complete the full controller frame. Prediction timestamps take
the latest completion across output shards. Reported feedback spacing is
output-to-next-output; output-to-next-input is reported separately. These include
observer/adapter effects and are not isolated kernel costs. No full-block
integration or tile reduction should start before this workstation gate passes.

### Adapter optimization baseline and rerun

Both original 6/12-tile layouts passed x86 and AIE exactly. Original AIE mean
feedback intervals were12.2775/9.2133us; simulation wall867.136/633.521s.
The 6-tile log reports800us total simulation despite last prediction117.776us.
Its profiles report scatter7548cc, gather7129cc, controller15333cc per call.
Controller cycles include waits and must not be summed with the other stages.

The generator now uses aligned16-byte copies for contiguous runs, zero vectors
for padding and scalar fragments where required. VM host emulation checks copy
indices only; Vitis compilation, cycle reductions and wall savings remain pending.
Run both x86/AIE commands above in fresh builds. Default AIE flags are now
`--profile --display-run-interval=10000`; no cycle cap is passed.
For an explicitly bounded diagnostic rerun, for example:

```bash
uv run --extra onnx python -m experiments.autoregression.test_adapters --aie --tiles 6 --aie-cycle-limit 1000000
```

Logs, Map_Report.csv and available function-profile text files are copied to
`results/<run>_diagnostics/`. Summary text includes the recorded command, final
simulator duration and controller/adapter cycle statistics when available.
Transfer that directory with the summary/captures for performance analysis;
it is not automatically tracked by the existing Git ignore exceptions.
Analyze-only mode still supports old manifests. A cycle cap is not an acceptance
criterion: require all ten complete frames and all four exact checks.

## Milestone 2B: full cached predictor feedback

`test_full_block` composes the existing cached conditional block, final affine
LayerNorm (eps2^-8), and prediction MLP (folded eval BatchNorm, ReLU). All model
parameters are synthetic. The `[4,192]` int8 scale2^-4 prediction is fed back
without requantization. Three common history latents initialize one group of
four candidates; first two conditioning frames are common, third uses candidate
action0. Calls4–10 use actual preceding predictions with candidate actions1–7.
Conditioning is supplied in advance, not generated from actions in this harness.
Group0 is reset only on call1; the cache persists for all ten invocations.
Calls3–10 produce eight future predictions. Outputs1/2 are drained and observed.

Two references are maintained: autonomous rollout and persistent reference replay
of actual hardware inputs. Replay still owns software KV, so it does not isolate
hardware internal-cache differences. Exact seed and feedback checks plus maximum
one-code replay disagreement are required. Autonomous drift is reported per call,
not hidden by changing tolerance. The fixture is tested to change predictions if
cache resets or conditioning order are wrong. Synthetic agreement is not model
accuracy. Failed replay is a diagnostic gate, not grounds to widen tolerance.

VM:

```bash
uv run --extra onnx python -m unittest experiments.autoregression.test_full_block_reference -v
uv run --extra onnx python -m experiments.autoregression.test_full_block --write --search-builds 1
```

VM generation found198 predictor tiles, two full768-byte latent replicas, six
128-byte output shards, and ten external input ports. Two scatters, gather, and
controller add four kernels; this is not a measured occupied tile count. Only
external conditioning/control inputs receive input files/PLIO connections.
The default search budget is64; the recorded VM check used1, so placement may
change in a default search. Adapters derive their maps after the selected lowering.

Workstation, stop on failure:

```bash
uv run --extra onnx python -m experiments.autoregression.test_full_block --x86 --search-builds 1
uv run --extra onnx python -m experiments.autoregression.test_full_block --aie --search-builds 1
```

Use fresh builds (the harness creates them), and transfer result summaries,
captures, fixture/comparison NPZs and diagnostics directories. No default cycle
limit; simulated-time updates every10000ns. Existing optional flags
`--aie-cycle-limit`, `--display-run-interval-ns`, `--hang-detect-time-ns` apply.
One simulator launch owns the cache and feedback loop. Do not call model.predict.

Reanalyze without compiling or launching simulation:

```bash
uv run --extra onnx python -m experiments.autoregression.test_full_block --analyze BUILD_DIRECTORY --simulator aie
```

The build's saved rollout_fixture.npz is the source for reanalysis (not newly
randomized weights). Manifests archive action schedule, physical ports, input
file hashes, graph hash and commit. Logs/profiles and partial captures survive
validation failure. Initialization is first observed history input beat to third
output completion; per-call gaps and seven dependent prediction intervals are
reported separately. Timing includes observation and adapter effects; it does
not measure independent-group throughput. Shared-prefix operations and full
conditioning generation remain deferred until the 2B workstation gate passes.

### Isolating the AIE translation exception

The original full-block x86 run passes; AIE fails during MeIr→UDM translation
before simulation. Root cause remains unconfirmed. Do not change control framing
or predictor placement while comparing these diagnostic modes.

`--topology acyclic --replay-inputs FILE` replaces the controller with two
independent kernels: a source emits all ten saved input frames; a sink drains
all ten predictions. There is no sink-to-source edge or synchronization token.
The source stores7680 int8 bytes; ITERS remains10. This graph can pipeline inputs,
so its output intervals are NOT dependent autoregressive response times.
Analysis checks exact prerecorded inputs and stateful replay, and explicitly
omits live-feedback acceptance. It cannot pass milestone2B.

`--scatter-output buffer` independently changes scatter outputs to explicitly
sized output buffers. Vector copy mappings are unchanged. Default is still
closed-loop/stream, including the controller scheduling separator.

First comparison, on workstation (compile only, no simulation):

```bash
uv run --extra onnx python -m experiments.autoregression.test_full_block --aie --compile-only --search-builds 1 --topology acyclic --replay-inputs experiments/autoregression/results/full_block_x86_1795657472121482517_feedback_input.txt
```

If this passes while the original closed-loop/stream fails, stop and transfer
logs/intermediates: the structural cycle is implicated, not proven to be the sole
cause. If it fails at the same phase, test buffered scatter without changing other
settings:

```bash
uv run --extra onnx python -m experiments.autoregression.test_full_block --aie --compile-only --search-builds 1 --topology acyclic --scatter-output buffer --replay-inputs experiments/autoregression/results/full_block_x86_1795657472121482517_feedback_input.txt
```

If buffered scatter passes, test it with real feedback:

```bash
uv run --extra onnx python -m experiments.autoregression.test_full_block --aie --compile-only --search-builds 1 --scatter-output buffer
```

Remove `--compile-only` and run x86 followed by AIE to validate whichever mode is
being tested numerically. Every command generates a fresh build. Compile success
is not simulation success. To simulate an already compiled tree without rebuilding,
run its `make x86sim` or `make aiesim AIESIM_FLAGS='--profile --display-run-interval=10000'`,
then use harness `--analyze BUILD_DIRECTORY --simulator x86|aie`.
Diagnostic frame arrays are saved in the build and results archive for reanalysis.
No default cycle cap is introduced. `--compile-only` requires --x86 or --aie.
Compiler Work/temp/*.json are archived under results/<run>_diagnostics/Work_temp
when the build returns or raises; if the compiler hangs, preserve them manually.
PCH files are excluded. Logs, generated layouts and node IDs must be compared
within their own build, since added source/sink kernels change compiler numbering.

### Current next gate: ordinary PLIO inputs plus gather/sink

The ordinary198-tile integrated predictor now compiles and simulates successfully
on the workstation. Full-wrapper acyclic/stream, acyclic/buffer and
closed-loop/buffer all still fail with the same MeIr→UDM exception. Do not repeat
those unchanged tests or wait longer after the exception.

New `--topology plio-gather` retains all twelve ordinary input PLIOs and the six
prediction output observers. Only a gather and independent draining sink are
added. There is no controller, source, scatter or input observer. It uses the
same synthetic parameters and performance stimulus as the successful ordinary
predictor experiment, including all ten prerecorded latent frames. Input/output
shape is [4,192] int8 scale2^-4; no arithmetic or cache-format changes.

Workstation first gate, compile only:

```bash
uv run --extra onnx python -m experiments.autoregression.test_full_block --aie --compile-only --search-builds 1 --topology plio-gather --baseline-project experiments/predictor_output/build/integrated_prediction_output_performance_aie
```

No replay capture argument is needed. Do not pass `--scatter-output buffer`:
this topology has no scatter. The default closed-loop mode remains unchanged.
Fresh build trees and compiler JSON/log archiving apply as before.

If this compiles, preserve diagnostics for comparison before reintroducing the
input-side wrapper. If it fails at the same stage, the next separate experiment
will remove the six predictor-output observation branches while retaining gather
and sink, to distinguish output broadcasting from gather integration. That
follow-up is not enabled in this change; keep observers for this first gate.

After compile success, numerical checks are available using --x86/--aie without
--compile-only, or by simulating the compiled tree and using --analyze. Analysis
checks the hashes of supplied input files and stateful reference replay. Inputs
are not observed on-chip in this diagnostic, so it does not claim exact captured
inputs, seed injection, feedback, or input-to-output response timing. It reports
prediction completion times and prerecorded output spacing only, and cannot pass
the autoregression gate. Preserve the input data directory for reanalysis.

For the successful ordinary baseline, --write creates a directory ending _write:
`experiments/predictor_output/build/integrated_prediction_output_performance_write`.
Its --aie build ends _aie. The earlier suffix-free make command was incorrect.

For this comparison, --baseline-project preserves the successful predictor's
pinned placement: it validates identical graph/top-level predictor structure,
weights and non-placement parameters before reusing parameters.h and predictor
pipeline metadata. It does not copy the old app wrapper. Incompatible baselines
are rejected. Without this option a fresh placement search may choose different
coordinates, even with SearchBuilds1, weakening the isolation comparison.

### Selective input isolation (2026-11-28)

The successful PLIO-gather AIE diagnostic also prints the range-check exception;
that message alone is not a fatal compiler result. Selective source tests keep
its ordinary performance workload, output gather/sink and six output observers.
They do not implement live feedback. Latent consumer endpoints resolve the norm
and residual replicas; every replica gets identical `[4,192]` int8/2^-4 frames.

Keep the successful baseline project on the workstation. Run norm and residual
first (each command runs x86 then AIE, in fresh directories):

```bash
for input_case in norm residual; do
  uv run --extra onnx python -m experiments.autoregression.test_full_block \
    --x86 --aie --search-builds 1 --topology plio-gather \
    --source-inputs "$input_case" \
    --baseline-project experiments/predictor_output/build/integrated_prediction_output_performance_aie || break
done
```

If both pass, run both replicas, initially without the input observer:

```bash
uv run --extra onnx python -m experiments.autoregression.test_full_block \
  --x86 --aie --search-builds 1 --topology plio-gather --source-inputs both \
  --baseline-project experiments/predictor_output/build/integrated_prediction_output_performance_aie
```

After that passes, repeat with `--observe-source`. This adds the source multicast
observer and requires all 7680 captured source codes to match the supplied frames.
No source observer means the numerical oracle uses supplied inputs, not measured
hardware input values. Return summaries, six output captures, and diagnostics;
include feedback_input.txt when observation is enabled. Compare outputs to the
passing PLIO-gather captures as well as the one-code stateful reference gate.

Separately test FIFO evaluation on the existing acyclic topology:

```bash
uv run --extra onnx python -m experiments.autoregression.test_full_block \
  --aie --search-builds 1 --topology acyclic --evaluate-fifo-depth \
  --replay-inputs experiments/autoregression/results/full_block_x86_1795657472121482517_feedback_input.txt
```

This independent flag sets `EVALUATE_FIFO_DEPTH=true`, adding only
`--aie.evaluate-fifo-depth`; it does not disable path balancing. Legacy
`SIM_FIFO=true` still enables both flags. Evaluation accepts `--aie` or `--write`,
not x86. `--write` emits a project/manifest; manual make must also pass
`EVALUATE_FIFO_DEPTH=true`. `--compile-only` can be added to any compiler test.

UG1076 (local 2026.2 guide pp79/81; workstation 2026.1.1) describes effectively
infinite FIFOs followed by simulation to estimate finite depths. This mode's
latency is not a hardware performance result. If it works, inspect Estimated FIFO
in the simulation run_summary, apply finite fifo_depth constraints, then rebuild
without evaluation. Archive copies available run_summary and FIFO reports; retain
the complete original simulation directory for the IDE's referenced artifacts.
Simulator hang detection/progress flags do not monitor the compiler. No default
cycle limit has been introduced.
