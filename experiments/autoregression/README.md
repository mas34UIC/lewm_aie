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
