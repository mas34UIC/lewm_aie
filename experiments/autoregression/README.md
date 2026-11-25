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
One input/output stream pair fits the AIE-ML core interface. Multicast branches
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
uv run --extra onnx python -m experiments.autoregression.test_autoregression --aie
```

Each command creates a fresh build tree and archives manifests/reference arrays
under `results/`; successful simulations also save captures, actual arrays, and
a text summary. Preserve the build/compiler logs if compilation fails. Transfer
the summaries and captures back to the VM. Do not proceed to milestone 2 until
both simulations terminate and all four exact checks pass.

Timing reports input/prediction observation completion timestamps and seven
feedback prediction spacings. Their difference is an observation-boundary
proxy, not kernel-only latency. Simulator wall time is reported separately.
Multicast routing, stream packing, cycle startup/draining and compiler placement
remain workstation checks. The local AMD guide is 2026.2; workstation tools are
2026.1.1, so compilation is the compatibility gate.

`AIEConfig.Feedback` is an experimental opt-in dictionary with `HistoryTokens=3`
and 96 packed signed int32 `SeedWords`. Its generated constants require a rebuild
when seeds change. The regular `predict()` method rejects this mode; the harness
launches one simulator and parses observations explicitly. Default graphs retain
the existing PLIO driver. This is intentionally not a general interactive API.
