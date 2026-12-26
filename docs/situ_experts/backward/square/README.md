# Reusing square NVFP4 weights in routed SiTU

On H128 the biggest gain over the previous NVFP4 path came at 128 to 256
slots per expert. Backward improved 8.9–14.6% there. Fused MXFP8 still wins
backward at those sizes. For D512 and 4,096 tokens the two recipes are
within 1% for the complete routed step.

## Using the option

```python
layer = rtx.BalancedMoE(
    768, 36, 128, top_k=6, shared_hidden_features=768,
    backend="nvfp4_situ_eden", device="cuda",
    situ_route_gradient="hidden", situ_rotation_size=16,
    situ_square_weights=True,
)
layer.autotune_experts_(x)
```

The same three settings work with `ConstrainedMoE`. For fixed routes pass
`route_gradient="hidden", rotation_size=16, square_weights=True` to
`situ_eden_routed_experts`. The option requires H128 and packed scales.
It affects only routed experts. The default remains row scaling.

The tuner uses a separate cache entry for square weights. It still chooses
the gate, derivative schedule, dX panels, K stages, gather, and X, Z and dY
tiles. The two weight transpose tiles and partner fusion no longer affect
this path. A manual schedule may retain these fields for paired comparisons.

## What changed

- Forward loads BF16 weights once per pack. Each warp chooses the lower
  squared error of the 4 and 6 grids over a 16×16 tile. A 512-thread block
  exchanges packed words through shared memory to store a 64×64 tile in
  both GEMM orientations. Gate and up are interleaved only for forward.
  The backward layout supports split dX panels directly.
- Only the backward copy survives in the saved tensors. The two copies can
  overlap temporarily during forward. With a 16×16 scale, transposing the
  nibbles and reordering the same scale bytes preserves the represented
  matrix exactly. They represent different values than row scaling.
- Backward reads those weights directly for dX and dHidden. That removes
  the two weight decodes, feature-axis rotations and requantizations.
  Both dW products keep their signed token-axis RHT16. The gradient
  operands still use MS-EDEN correction and stochastic scale rounding.
  The scale finalization shares a launch with the remaining dW preparation.
- The initial direct stores offset most of the savings. Coalescing both
  layouts and packing four scale bytes per store made the combined time
  improve. [Prototype measurements](prototype.json) compare this design
  with the [previous schedule](../partners/README.md) on GPU 0. The
  following tables use fresh measurements of the integrated code on GPU 1.

## Full routed step on RTX 5090

[Small cases](extra.json) and [larger cases](main.json) use the same
shuffled routes, BF16 parameters and hidden sizes in each pair. Both use
NVFP4 forward and charge current maxima. MX uses the existing fused
MXFP8 backward with power-of-two factors. Timing covers gather, routed
SiTU projections, weighted combine and all four gradients, including
route weights. It excludes routing decisions, shared experts and optimizer.
Each speedup is control time divided by candidate time. Times show pooled
medians. Peak MiB measures incremental compiled allocation outside CUDA
graph pools, including output and gradients and excluding resident inputs.

| Tokens | D | Experts × slots | k | MX B µs | Square B µs | F vs MX | B vs MX | F+B vs MX | Peak MiB square / MX |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 512 | 32 × 128 | 4 | 41.1 | 54.5 | 1.073× | 0.753× | 0.870× | 16.7 / 39.4 |
| 2,048 | 512 | 32 × 256 | 4 | 51.5 | 71.2 | 1.127× | 0.723× | 0.856× | 24.1 / 60.6 |
| 1,536 | 768 | 36 × 256 | 6 | 78.7 | 91.9 | 1.296× | 0.858× | 1.019× | 36.3 / 95.9 |
| 4,096 | 512 | 32 × 512 | 4 | 84.7 | 95.3 | 1.180× | 0.889× | 0.995× | 43.2 / 103.1 |
| 3,072 | 768 | 36 × 512 | 6 | 147.8 | 125.2 | 1.129× | 1.180× | 1.160× | 65.0 / 160.5 |
| 8,192 | 512 | 32 × 1,024 | 4 | 183.9 | 162.5 | 1.092× | 1.133× | 1.119× | 95.0 / 192.2 |
| 7,680 | 768 | 36 × 1,280 | 6 | 424.7 | 278.5 | 1.040× | 1.531× | 1.363× | 153.2 / 351.8 |
| 4,096 | 1,024 | 64 × 512 | 8 | 426.5 | 260.0 | 1.014× | 1.644× | 1.392× | 141.8 / 356.2 |
| 12,288 | 768 | 36 × 2,048 | 6 | 766.7 | 435.3 | 1.015× | 1.763× | 1.489× | 236.9 / 540.3 |

For the smallest three shapes we also directly compared square weights
with row-scaled NVFP4 at the same schedule. Min and max are the four
group speedups for the combined step.

| Tokens | D | F vs row | B vs row | F+B vs row | Min | Max |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 512 | 1.000× | 1.146× | 1.095× | 1.093× | 1.097× |
| 2,048 | 512 | 1.004× | 1.089× | 1.060× | 1.057× | 1.063× |
| 1,536 | 768 | 1.057× | 1.112× | 1.091× | 1.090× | 1.093× |

Torch 2.15.0+cu132, CuTe DSL 4.9. We replayed the prior schedules without
retuning. After warmup each comparison used ABBABAAB, BAABABBA, BAABABBA
and ABBABAAB with four seconds between groups. A is the control. Each
sample averaged 12 forward/backward CUDA graph replays. The reported
ratio is the reciprocal of the median of the four within-group ratios
of median times B/A. Small differences near parity are inconclusive.

## Numerical cost

[Raw comparisons](numerics.json) use an unquantized FP32 reference.
The first four metrics are relative L2 errors. The last is cosine
similarity of the first Muon direction with independent gate and up
matrices. Each cell averages eight draws on each of three shapes
(D512 at 1,024 and 4,096 tokens, D768 at 3,072). We keep routes and
weights fixed across arms. Sparse dY keeps about 15% of tokens. The dY
stress case multiplies every 97th channel by 16. The weight stress case
multiplies the intersections of every 32nd row and 64th column by 32
in both weight tensors.

| Inputs | Recipe | dX | dGate/up | dDown | dRoute | Muon cosine |
|---|---|---:|---:|---:|---:|---:|
| Normal | Row | 25.68% | 25.84% | 23.51% | 24.91% | 0.9175 |
| Normal | Square | 25.22% | 26.21% | 25.38% | 26.13% | 0.9128 |
| Normal | MXFP8 | 15.03% | 15.04% | 19.49% | 23.15% | 0.9671 |
| Sparse dY | Row | 25.73% | 24.77% | 22.68% | 24.93% | 0.7611 |
| Sparse dY | Square | 25.22% | 25.15% | 24.62% | 26.07% | 0.7583 |
| Sparse dY | MXFP8 | 15.05% | 15.06% | 19.53% | 23.03% | 0.9706 |
| dY spikes | Row | 26.15% | 26.31% | 23.49% | 25.38% | 0.9183 |
| dY spikes | Square | 25.16% | 26.16% | 25.37% | 26.01% | 0.9161 |
| dY spikes | MXFP8 | 15.02% | 15.03% | 19.49% | 23.03% | 0.9694 |
| Weight spikes | Row | 21.75% | 25.53% | 21.91% | 21.29% | 0.9267 |
| Weight spikes | Square | 21.00% | 26.65% | 23.83% | 21.15% | 0.8641 |
| Weight spikes | MXFP8 | 15.90% | 15.90% | 18.22% | 18.33% | 0.9737 |

Square scaling improves normal dX error but worsens down-weight and
route gradients. The largest directional penalty appears with isolated
weight spikes. The shared scale now covers 256 weights, so one outlier
can affect 16 rows. Keep this choice explicit, particularly for Muon.
The direction check is a single update at zero momentum.

## Short training comparison

[Training records](training.json) include hashes for initialization,
training tokens and held-out tokens. Three paired seeds each trained a
30,232,332-parameter TinyStories byte decoder for 600 AdamW updates
(2,457,600 targets). Each layer has 16 H128 experts, top-4 and one shared
H512 expert. The [fixed schedule](train_plan.json) is the same for both
arms. The two arms used separate HOME RTX 5090s. Each validation uses
65,536 held-out targets. Common evaluation
runs the same BF16 expert code on each trained model.

| Seed | Row loss | Square loss | Row accuracy | Square accuracy | Common row loss | Common square loss |
|---:|---:|---:|---:|---:|---:|---:|
| 711 | 1.06731 | 1.07240 | 67.340% | 67.194% | 1.06603 | 1.07112 |
| 712 | 1.08822 | 1.08261 | 66.708% | 66.888% | 1.08723 | 1.08057 |
| 713 | 1.07287 | 1.07958 | 67.245% | 66.928% | 1.07124 | 1.07893 |
| Mean | 1.07613 | 1.07819 | 67.098% | 67.003% | 1.07483 | 1.07687 |

This is a short AdamW comparison. It cannot establish long-run equivalence
or predict convergence under Muon.

## Implementation checks

All 155 SiTU test cases passed across the two suites and the focused
rerun after fixing an import. Checks include all five hidden adjoints,
byte-exact transposition of payloads and scales, invalid slots, independent
gradients, dX panels, both layer APIs, RNG preservation during tuning,
compiled backward and graph replay. Compute Sanitizer memcheck reported
zero errors on the nine square oracle and byte layout tests. CUDA API
error reporting was disabled for the [driver probes](../h128/README.md).

## Reproduce

Run from the checkout with the same TinyStories token file available
for training. Each timing JSON also contains its input schedules.

```bash
report=docs/situ_experts/backward/square
out=$(mktemp -d)
python -m benchmarks.compare_situ_experts "$out/extra.json" --plans "$report/extra.json" \
  --plan-shapes --route-gradient hidden --rotation-size 16 --square-weights \
  --memory --replays 12 --control fused_mx row
python -m benchmarks.compare_situ_experts "$out/main.json" --plans "$report/main.json" \
  --plan-shapes --route-gradient hidden --rotation-size 16 --square-weights \
  --memory --replays 12 --control fused_mx
python -m benchmarks.check_situ_rotations "$out/precision.json" \
  --plans "$report/numerics.json" --samples 8 --square
python -m benchmarks.train_dense_situ hidden "$out/row" --experts \
  --rotation-size 16 --expert-plan "$report/train_plan.json"
python -m benchmarks.train_dense_situ hidden "$out/square" --experts \
  --rotation-size 16 --expert-plan "$report/train_plan.json" --square-weights
python -m pytest -q tests/test_situ_experts.py tests/test_situ_eden.py
```
