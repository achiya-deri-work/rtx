# Training schedule selection for experimental NVFP4 modules

[E36 layer selection](e36/README.md) checks both MoE expert types through the layer API, fresh-process cache reuse, independent fullgraph timing and matched three-seed training.

[Optimizer-prepared SiTU schedule selection and convergence](../directional/writeback/selection/README.md) covers full E128 training and the E32 graph-local check.

The [D512 direct projection follow-up](full_n/README.md) compares the updated quick search against MXFP8 at 8K, 16K and 32K tokens. Both 5090s select the new output tile order at 32K QKV.

Use a measured schedule when a shape recurs across many layers or runs. A short experiment can spend more time searching than it recovers. The [timings](timings.csv) compare each module with its own untuned NVFP4 schedule. The separate [MXFP8 scorecard](../coverage.csv) uses a different control.

## Tuned versus untuned NVFP4

Each cell gives forward / backward / combined speedup. Dimensions are local tokens × model width × projection output or gated width.

| Shape | Policy | [GPU 0](gpu0.json) | [GPU 1](gpu1.json) |
|---|---|---:|---:|
| QKV 4096 × 512 × 1536 | Direct | 0.995 / 1.001 / 1.000 | 1.015 / 1.053 / 1.038 |
| O 4096 × 512 × 512 | Direct | 0.962 / 1.178 / 1.116 | 1.042 / 1.168 / 1.133 |
| O 8192 × 768 × 768 | RHT16 | 1.089 / 1.239 / 1.204 | 1.011 / 1.254 / 1.193 |
| GQA 8192 × 1024 × 1536 | RHT16 | 1.037 / 1.055 / 1.052 | 1.035 / 1.057 / 1.051 |
| SiTU 4096 × 512 × 1280 | RHT16 | 1.041 / 1.184 / 1.140 | 1.044 / 1.190 / 1.145 |
| SiTU 8192 × 1024 × 2560 | RHT16 | 1.001 / 1.098 / 1.067 | 0.999 / 1.094 / 1.064 |

Both cards chose the 64×32×128 joint transpose for small SiTU and 64×64×256 for large SiTU. Both picked concurrent gradients with a 64×64 weight-gradient tile for D512 O. Its forward slowed on GPU 0, where only the backward schedule changed. D512 QKV kept the constructor configuration on GPU 0 and was within noise there. D768 O saved 14–16 µs per call. That works out to roughly 420,000–450,000 calls to amortize a cold search.

All 12 searches reloaded without additional evaluations in 2.7–5.0 ms, compared with 4.2–15.9 seconds cold. The two partial dense searches stopped at six and seven trials. Before the fix, a fresh process continued partial searches for another 9–10 seconds. All 36 replay comparisons had zero measured relative L2 error and matched RNG progression. This checks implementation agreement within each numerical policy. It does not establish convergence or equivalence to higher precision.

## How to use it

```python
from rtx.experimental_eden_layers import EdenProjection, EdenSiTU

qkv = EdenProjection(qkv_weight)
mlp = EdenSiTU(gate_up_weight, down_weight)
for layer in (qkv, mlp):
    layer.autotune_(x, effort="quick", output_dir="./training_cache")
    print(layer.tuning_result(x).config)
```

Pass contiguous BF16 parameters and representative contiguous BF16 inputs on the same SM120 device. Use 128-aligned matrix dimensions and flattened row counts. Tune eagerly before compiling or capturing the model. The training objective includes forward and all input and weight gradients. A frozen backbone or forward-only workload may prefer another schedule. [Inference](../../inference.md) has a separate weight snapshot and tuner.

* Bind each flattened row count once per module. A different batch and sequence split with the same row count reuses the binding. Unseen sizes use the constructor schedule. Moving the module clears bindings. Checkpoints contain only the original parameters.
* The default projection uses RHT16. Opting into `EdenProjection(weight, gradient_policy="direct")` changes the backward arithmetic. It skips rotations and can retain either BF16 sources or prepacked columns. Both projection policies use fixed 4/6 forward scaling, which can clip outliers. Dense SiTU keeps 1×16 scaling, row equalization and RHT16. The tuner cannot switch numerical policy.
* These adapters consume the trial limit, soft time limit and cache behavior from `rtx.AutotunePolicy`. The quick preset admits eight trials over 15 seconds. An active compilation can overrun the limit. Reuse accepts a compatible measured winner even after a partial search. To extend the search, pass `tuning_policy=rtx.AutotunePolicy.preset("balanced", cache_behavior="refine")` in place of `effort`. The low-level dense tuning function still resumes by default.

## Measurement

Two HOME RTX 5090s with Torch 2.15.0+cu132 and CuTe DSL 4.9. The first process started with an empty trial journal on each board. A second process required the same context and winner with zero new trials. GPU 1 reversed case and capture order. The two schedules share inputs and BF16 parameters. Three draws per shape include a zero-row stress case. Replay checks the RNG state and relative L2 for outputs and all gradients against the original schedule.

Each phase uses fullgraph Inductor and explicit CUDA Graphs. After warmup we interleaved ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. Per arm there are 16 samples, each averaging 12 replays. Percentiles interpolate between sample means. Speedup is the reciprocal median of the four tuned-to-default group median ratios. The amortization estimate divides cold tuning time by median paired group savings, only when all four groups improved. It excludes fullgraph compilation, optimizer and other model costs. These are layer measurements.

Reproduce in empty directories. Add `--reverse` to both invocations for the second card.

```sh
python -m benchmarks.qualify_eden_training ./trial
python -m benchmarks.qualify_eden_training ./trial --replay
```

## Two-choice projection gradients

The [E32 gradient study](../gradient_diagnosis.md) traced an early V gradient spike to the derivative returned by the attention output projection. The [paired training runs](../masked_e32/selective_dy/README.md) favored changing how the incoming gradient is encoded for dX at Q, K and O. This remains an experimental numerical choice. The default stays RHT16.

```python
from rtx.experimental_eden_layers import EdenProjection

qkv = EdenProjection(qkv_weight, gradient_policy="direct", dx_fit="qk")
out = EdenProjection(out_weight, gradient_policy="direct", dx_fit="all")
qkv.autotune_(qkv_input, effort="quick")
out.autotune_(out_input, effort="quick")
```

Supply contiguous BF16 parameters and examples with full 128-wide tiles. Use `qk` only for [3D, D] weights with contiguous Q, K and V bands in that order. The caller must check the order. Interleaved heads and unequal-width GQA are outside this layout. For each selected 16-channel block the kernel chooses the FP4 direction with higher squared cosine from fits to 6 and 4, then applies MS-EDEN scale correction. V retains its original payload codes. The shared outer factor on the dX side can still change V's rounded scales. The local dW path retains the original token-axis packing, given the same inputs and random draws.

The tuner keeps the fit fixed and uses separate cache entries per policy. For the original direct arithmetic, omit `dx_fit`. To generate the scale samples in the packer under static Torch 2.15 Inductor, use `rtx.experimental_dx_inductor.ProjectionScaleRounding()` as the post-grad custom pre-pass. It includes the existing dense rounding pass. Eager execution and Torch 2.14 use materialized random samples.

The [replay script](../../../benchmarks/qualify_eden_dx_fit.py) binds the archived schedules to the modules to isolate arithmetic. It checks the five validation points, all training loss, accuracy and gradient-norm readings, finite optimizer state, final native evaluation and CUDA RNG against [the original runs](../masked_e32/out_mean/README.md). Run from the repository root using the original corpus and Torch 2.15 on the corresponding HOME boards.

```sh
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.qualify_eden_dx_fit 0
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.qualify_eden_dx_fit 1
```
