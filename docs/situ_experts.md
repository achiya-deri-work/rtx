# SiTU-EDEN for shared and routed experts

[Sparse forward and compiled BF16 backward](situ_experts/backward/compact/README.md)
covers the compact weight reduction, gradient cast and paired 30M and 252M
decoder studies. At 128 experts the new forward schedule reached parity
with the baseline, and the full routed operation reached 1.37×.

[RHT16 backward profiling](situ_experts/backward/presigned/README.md) covers
eight routed H128 workloads from 4K to 32K tokens. Applying the signs before
the transpose improved backward by 1.9–4.9% at fixed schedules.

[Square weight reuse](situ_experts/backward/square/README.md) is an experimental
training option for routed H128 experts. Set `situ_square_weights=True`,
`situ_route_gradient="hidden"` and `situ_rotation_size=16` on either layer.
For fixed routes use `square_weights=True`, `route_gradient="hidden"` and
`rotation_size=16`. It changes forward rounding and two backward products.
The tuner keeps the numerical choice fixed. Shared experts are unchanged.

For the [E36 training recipe and layer results](nvfp4_goal/training_tuning/e36/README.md), add
`situ_fixed_weight_scale=True` and `situ_shared_rotation_size=16` to
the square-weight layer. The first option uses a fixed 2⁻¹⁰ outer
multiplier on routed weights. The local 16×16 scales still choose between
4 and 6. Magnitudes above 1.75 saturate the /4 scale and above 2.625
even /6 saturates. Leave this option off for current-weight scaling.
The functional routed operator calls it `fixed_weight_scale`.
The second option selects the shared expert's backward Hadamard width
independently of the routed experts. Shared weights retain 1×16 scales.

Call `layer.autotune_(x, tuning_policy=policy, output_dir=cache)` before
compilation. An explicit `rtx.AutotunePolicy.preset("quick")` reuses
both routed and shared winners, even after a partial search. Pass
`cache_behavior="refine"` to the preset with a larger trial budget to
continue searching. Routed weight scaling and shared rotation each have
their own cache identity. Changing one preserves the other search.

The [joint operand preparation study](situ_experts/backward/partners/README.md)
measures the row-scaled H128 RHT16 schedules. The expert tuner can combine
the two backward operand packs at either projection or both. It also
retains the separate launches.

The [small H128 study](situ_experts/backward/small/README.md) compares
the fused projection and the single-pass derivative for RHT16. The
autotuner tries both. At 4,096 tokens and D512 the fused MXFP8 backward
still wins for throughput.

The [H128 rotation study](situ_experts/backward/rotations/README.md) covers
faster backward packing, shorter signed Hadamard transforms and three matched
training seeds. To try it, use `situ_route_gradient="hidden"` with
`situ_rotation_size=16` on either MoE layer. The functional API uses
`route_gradient="hidden", rotation_size=16`. Sizes 16, 32 and 128 are
available. The default stays 128. The tuner keys on the selected size and
keeps it fixed. Shared experts default to 128.

The [H128 study](situ_experts/backward/h128/README.md) compares six
routed workloads, including peak memory, and explains when the tuner tries
the fused projection first. The [wider derivative study](situ_experts/backward/adjoint/README.md)
covers H256 and the earlier H128 plans.
[Optimized routed backward](situ_experts/backward/optimized/README.md) covers the
integrated kernels and panel tuning. To use that
recipe, add `situ_route_gradient="hidden"` to the layer below. The default
remains `"output"`. The [initial profile](situ_experts/backward/README.md)
records the earlier isolated row-cast experiment.

The [dW locality study](situ_experts/backward/groups/README.md) covers
expert grouping and the `reverse_x` tuning option for large packed inputs.

Use `backend="nvfp4_situ_eden"` to try the [dense SiTU training recipe](dense_situ_training.md)
on both parts of a MoE. The existing `nvfp4` and `mxfp8` backends keep their current behavior.
This experimental path changes both the activation and the numerical recipe relative to
ordinary SwiGLU. The comparisons below use SiTU on both sides. The first tables
use the default output-based route gradient. See [hidden-width results](#hidden-width-results-on-rtx-5090)
for the lower-memory option.

```python
import torch
import rtx

layer = rtx.BalancedMoE(
    768, 36, 128, top_k=6, shared_hidden_features=768,
    backend="nvfp4_situ_eden", device="cuda",
)
x = torch.randn(7680, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
layer.autotune_(x, effort="quick")  # optional, before compiling or capturing
y = torch.compile(layer, fullgraph=True, dynamic=False)(x)
y.float().square().mean().backward()
```

`ConstrainedMoE` accepts the same backend for one 2D pool. Balanced routing also accepts
dense batches and packed `cu_seqlens`. Use `layer.autotune_experts_(x)` to tune just the
routed training path. The router keeps its own tuning policy. For fixed assignments use
`situ_eden_routed_experts(x, gu, down, route, schedule=...)` from
[`rtx.experimental_situ_moe`](../rtx/experimental_situ_moe.py). It returns FP32.
The module adds the shared branches in FP32 and returns BF16.

## Performance workloads for routed H128

Use **4,096 local input tokens** as the training performance floor. Prioritize
8,192 and above. Count the input rows seen by one routed invocation on one
GPU, before top-k expansion. Gradient accumulation and other ranks do not
increase the work available to that invocation. This is a measurement
priority. Smaller inputs still support training and remain in correctness tests.

Keep an eye on live slots per expert, too. At 8,192 tokens, 128 experts and
top-4, each expert handles just 256 assignments. The H128 training suite
includes that sparse case alongside 512–2,048 slots per expert. Explicit
`--plan-shapes` still replays historical experiments at their original sizes.

```bash
python -m benchmarks.compare_situ_experts training.json --h128-training \
  --route-gradient hidden --rotation-size 16 --control fused_mx --tune 8 --replays 12
python -m benchmarks.compare_situ_inference inference.json
```

Add `--square-weights` to either command to test weight reuse. The
[small inference study](situ_experts/inference/README.md) measures forward
alone with gradients disabled. The training comparison measures forward,
backward and their combined time separately.

## What is shared with dense SiTU

- Model width, routed hidden width and each active shared hidden width must be multiples
  of 128. Weights remain BF16 in their original logical gate, up and down projections.
  No optimizer or checkpoint migration is required.
- A joint current-step reduction derives the token equalizer and the three FP32 outer
  scales. Each outer scale covers its full operand, including all routed experts.
  Local scales choose between 4 and 6 per 16 values by default. The SiTU output uses a fixed
  outer scale of 1/16. The gate epilogue saves tiled BF16 preactivations and emits
  the packed down input directly.
- Token input is packed once before gathering. Expert capacity rounds up independently
  to 128, including for a partially filled last tile. A checked index per physical row
  prevents dummy assignments from contributing to route gradients.
- All four backward projections use NVFP4. Each pair has matching signed Hadamard
  transforms over 128 values by default. The transformed gradient uses MS-EDEN correction and
  stochastic scale rounding. Its partner comes from the decoded forward operand.
  Token-axis transforms and transposes stay within an expert. Full gradients use
  disjoint slices of one random draw. Only first-order gradients are supported.
- By default the route gradient uses the rounded expert output and upstream FP32 gradient.
  One warp computes that dot, stores weighted BF16 dY for dW and prepares its
  rotated FP4 copy for the hidden gradient. The original 32-column reduction order
  is preserved. The final dX sums contributions back into token order.
- The routed tuner searches complete steps with fixed assignments. It varies TMA
  and ping-pong gates, fused and separate SiTU derivative kernels, partner tiles,
  K stages and scale stores. It checks outputs and gradients at fixed RNG state,
  then times CUDA graphs. Shared projections use the separate dense tuner.
  Explicit tuning binds plans to the module before compilation.

## Short training check

Six matched TinyStories byte-LM runs used a 30,232,332-parameter decoder with six
layers, width 512, 16 H128 experts, top-4 and one H512 shared expert. Each update
routes one pool of 8 × 512 tokens. Each seed used identical starting weights,
training bytes, evaluation bytes and FP32-master AdamW settings across arms.
Evaluation used the same disjoint 65,536 targets after 300 updates (1,228,800
training targets). These are short checks for learning stability.

| Seed | MX backward loss | EDEN loss | MX accuracy | EDEN accuracy |
|---|---:|---:|---:|---:|
| 711 | 1.2541 | 1.2639 | 61.88% | 61.81% |
| 712 | 1.2846 | 1.2652 | 60.92% | 61.47% |
| 713 | 1.2642 | 1.2690 | 61.75% | 61.40% |
| Mean | 1.2676 | 1.2660 | 61.52% | 61.56% |

Both arms used SiTU and NVFP4 forward. The control uses the previous 4/6 routed
path and dense NVFP4 shared layer with MXFP8 backward. Forward scaling also changes
in EDEN, so this compares the two recipes. Under a common BF16 expert evaluation,
mean loss was 1.2664 and 1.2646 respectively. [Logs and hashes](situ_experts/training.json)
include per-seed curves and clipping counts.

```bash
for mode in mx eden; do
  python -m benchmarks.train_dense_situ "$mode" results/situ-experts --experts --steps 300 --seeds 711 712 713
done
```

## Routed expert timings

These are compiled CUDA graph measurements on a single RTX 5090 running PyTorch
2.15.0+cu132. They include gathering, current scale reductions, packing, SiTU,
grouped GEMMs, combine and all gradients including route weights. They exclude
the router, shared expert, optimizer and startup. Each pair uses the same
shuffled, balanced assignments and upstream gradient. All token counts are
real, with no padding for these rows.

The controls are the public AMAX SiTU path and the internal fused SiTU gate
with specialized MXFP8 backward. The latter computes its factors inside the
timed region. Each control uses its existing schedule. The table uses the
faster control by joint time on each workload. A value above 1 favors EDEN.

| Tokens | D | Experts × H | Top-k | Capacity | Control | Forward | Backward | Joint | Control → EDEN joint µs |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 4,096 | 512 | 32 × 128 | 4 | 512 | Fused | 1.177× | 0.630× | 0.788× | 156 → 198 |
| 7,680 | 768 | 36 × 128 | 6 | 1,280 | Fused | 1.046× | 0.826× | 0.874× | 576 → 659 |
| 15,360 | 768 | 60 × 256 | 4 | 1,024 | AMAX | 0.984× | 0.946× | 0.956× | 1,246 → 1,303 |
| 30,720 | 768 | 60 × 256 | 4 | 2,048 | Fused | 1.062× | 1.048× | 1.052× | 2,651 → 2,518 |

The largest shape won all four groups against both controls. At H128, each
routed slot still needs a full model-width gradient, two dY orientations and
a route dot, while each projection has a short hidden dimension. The hidden
variant below reduces this overhead and wins at 7,680 tokens.

[Raw pairs](situ_experts/paired.json) contain every measured interval.
The four groups used `ABBABAAB BAABABBA BAABABBA ABBABAAB`, four seconds
apart, with five forward/backward replays per sample. Each speedup is the
reciprocal of the median of within-group B/A latency ratios. The reported
microseconds are pooled medians. The [eight trials per shape](situ_experts/trials.json)
used ordered assignments before the final dY fusion. Those same plans were
held constant for the final shuffled comparison. The current tuner uses a
new cache revision for the fusion.

```bash
python -m benchmarks.compare_situ_experts results/paired.json --plans docs/situ_experts/paired.json
python -m benchmarks.compare_situ_experts results/retuned.json --tune 8
python -m pytest -q tests/test_situ_experts.py
```

## Computing route gradients at hidden width

Set `situ_route_gradient="hidden"` on the SiTU-EDEN module, or pass
`route_gradient="hidden"` to the functional API. This is an explicit training
choice. The default `"output"` keeps the dot against the saved rounded expert
output. Both modes have the same forward, including the FP32 weighted combine.
They have separate tuning contexts and support the same BF16 model parameters.
The hidden path tunes `strips_wide` and `wide_route` alongside `strips` and
`wide_refine`. The wider split kernels use FP32 hidden scratch. The fused
`wide_route` kernel avoids that allocation.

For one assignment let `G` be the token gradient, `r` its route weight,
`Z` the decoded SiTU product, and `W` the down projection in [D,H] order.
In real arithmetic the contribution to the token is `r Z W^T`. The hidden
calculation uses

```text
P = G W
dr = sum(P * Z)
dZ = P * r
dW = transpose(G) (r Z)
```

- dHidden rotates and stochastically packs G once per token. The packed
  payload and scale bytes are gathered for the grouped projection.
  The derivative kernel takes the route dot before applying the route weight.
  One FP32 partial covers 128 hidden channels. No division by r is required.
- dW gathers G directly inside the expert-local transpose and rotation. Its
  partner applies r while decoding Z, before the token-axis transform.
  The token-axis rotation still depends on assignments. The two products
  use independent draws.
- The BF16 expert output is still produced for forward combine. It no longer
  lives until backward. The expanded BF16 slot gradient is also eliminated.
  Packed copies, token-order G and the final expert dX still involve D.

The equivalence holds before rounding. Hidden mode approximates P with the
NVFP4 projection, shares stochastic rounding across the routes of a token and
changes both dW operands. The approximate route dot can change later hard
assignments. Each of the four gradients has a separate quantized reference test.

### Weighted activation scales

A fixed outer factor inherited from Z loses range when r is small. The new
outer uses the maximum positive E4M3 scale code of Z and the maximum absolute
route weight. Decoded Z is bounded by six times that local scale divided by 16.
The normalized 128-point transform amplifies the peak by at most sqrt(128),
so the bound uses 12 and reserves space for the 4-grid on E4M3. This needs
two metadata reductions and avoids scanning the full weighted activation.

[Gradient measurements](situ_experts/hidden_gradients.json) list relative L2
error and cosine similarity in that order. The comparison against output
mode lists dX, dGateUp, dDown and dRoute. The dW sweep compares to FP32
using the same decoded Z. Across the first three shapes, dividing the weights
by 32 drove fixed-scale dW relative error to 99.98–100%. Calibrating from
metadata held error at 13.04–13.07% for all three route multipliers.
These are fixed-draw synthetic probes.

### Hidden-width results on RTX 5090

[Paired measurements](situ_experts/hidden_pairs.json) use the four schedules
above for both EDEN variants. This isolates the route calculation and saves
retuning. Each MXFP8 comparison uses the previously faster control for its
shape. The timing boundary and four-group order match the earlier experiment.
Peak memory is the incremental PyTorch CUDA allocation of a warmed compiled
routed forward and backward outside graph capture. It includes the returned
outputs and gradients and excludes resident inputs, weights and optimizer.
Peak values are rounded to the nearest MiB.

| Tokens | Experts × H | Backward vs output | Joint vs output | Joint vs MXFP8 backward | Peak MiB, output → hidden | Peak MiB, MXFP8 backward |
|---|---:|---:|---:|---:|---:|---:|
| 4,096 | 32 × 128 | 1.019× | 1.016× | 0.782× | 68 → 43 | 103 |
| 7,680 | 36 × 128 | 1.315× | 1.225× | 1.068× | 254 → 152 | 351 |
| 15,360 | 60 × 256 | 1.199× | 1.133× | 1.085× | 406 → 275 | 642 |
| 30,720 | 60 × 256 | 1.219× | 1.149× | 1.210× | 792 → 506 | 1,181 |

At 7,680 tokens the removed saved tensor alone accounts for 67.5 MiB
(36 × 1,280 × 768 × 2 bytes). Lower temporary allocation also matters.
At 4,096 tokens, the 1.6% gain over output mode is small. The existing
MXFP8-backward implementation still leads there.

[Three hidden runs](situ_experts/hidden_training.json) reused the earlier
training setup. Initialization, training and evaluation hashes match the
[output and MXFP8 runs](situ_experts/training.json) per seed. The experiment
changes only the routed branch relative to EDEN output mode.

| Route recipe | Validation loss | Byte accuracy | Common BF16 loss |
|---|---:|---:|---:|
| MXFP8 backward | 1.2676 | 61.52% | 1.2664 |
| EDEN output | 1.2660 | 61.56% | 1.2646 |
| EDEN hidden | 1.2690 | 61.35% | 1.2672 |

Hidden mode trailed output by 0.0030 loss and 0.21 percentage points of
accuracy on average. Keep this opt-in pending longer runs. The training
checks use H128. The H256 results cover timing and gradient checks only.

```bash
python -m benchmarks.compare_situ_experts results/hidden.json --route-gradient hidden --plans docs/situ_experts/paired.json --memory --control output previous_best
python -m benchmarks.check_situ_hidden results/gradients.json
python -m benchmarks.train_dense_situ hidden results/situ-experts --experts --steps 300 --seeds 711 712 713
```
