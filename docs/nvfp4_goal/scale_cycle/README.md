# Cycling the routed expert weight scales

**Keep ordinary 4/6 scales.** Changing the outer scale each update barely moved learning at E128. Only one of three seeds per optimizer improved late loss at equal tokens. Both native and common BF16 mean loss rose slightly. The results do not establish systematic harm, and they miss the [predeclared conditions](protocol.md) for recommending the change.

[Interactive comparison](index.html) · [Rounding mechanism](mechanism.md) · [Reproduction](reproduce.md) · [Per-seed changes](effects.csv) · [Group results](summary.csv) · [Timing and memory](speed.csv)

## What changed

On both HOME RTX 5090s we replayed the [four-layer 165.6M decoder](../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/README.md) with D768, 128 H128 experts, four routes per token, 32,768 targets per update and BF16 attention. The experiment cycles the FP32 outer factors of the routed gate/up and down weights through eight offsets. Every step still uses one 16×16 square 4/6 fit per tile for both weight orientations. No extra GEMMs or random draws. All evaluations restore the ordinary factors.

The [frozen-weight probe](mechanism.md) explains why we tried this. Averaging eight decodes of the same weights cut squared reconstruction error by 37–38%. Individual decodes were essentially unchanged. Training takes one phase per update and never computes the average. It did not realize a comparable benefit.

## Matched data

The entries are mean held-out next-byte scores at steps 2,600 through 3,000, sampled every 100 steps and averaged within each seed before combining seeds. Each final checkpoint saw 98,304,000 training targets. MXFP8 covers all measured projection families in both directions. Both NVFP4 arms use ordinary NVFP4 validation.

| Optimizer | MXFP8 loss | Ordinary NVFP4 loss | Cycle loss | Cycle − ordinary BF16 loss | Ordinary accuracy | Cycle accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Muon | 0.576711 | 0.584976 | 0.585142 | +0.000150 | 81.322% | 81.309% |
| AdamW | 0.620466 | 0.625566 | 0.625710 | +0.000151 | 80.117% | 80.113% |

The BF16 column compares the two trained NVFP4 models under the same BF16 evaluation, which also recalculates routing in FP32. At the separate 3,000-update endpoint, both Muon arms missed the frozen limits. Cycling gave an upper loss difference of +0.01097 against a maximum of +0.00966 and a lower accuracy difference of −0.349 percentage points against a minimum of −0.294. Both AdamW arms passed. These are paired one-sided 95% bounds on three seeds with the original MXFP8 margins.

## Matched GPU time

All 30 new late budgets were within 0.024% of the corresponding MXFP8 times. The mean loss change from cycling was tiny relative to seed variation. Ordinary NVFP4 already beat MXFP8 at equal time on both metrics for each optimizer.

| Optimizer | MXFP8 loss / accuracy | Ordinary NVFP4 | Cycle | Ordinary / MX speed | Cycle / MX speed |
|---|---:|---:|---:|---:|---:|
| Muon | 0.576711 / 81.560% | 0.562258 / 82.013% | 0.562139 / 82.005% | 1.313× | 1.313× |
| AdamW | 0.620466 / 80.267% | 0.597518 / 80.938% | 0.597447 / 80.949% | 1.345× | 1.347× |

Speed is the mean fixed-token throughput ratio over three seeds after the first 100 updates. Timings include the optimizer and exclude setup, logs and evaluation. The comparison reuses the original training schedules and archived controls to isolate the numerical change. Small speed differences across sessions are descriptive. The [newer router replay](../price_layout/library/README.md) measures a different execution schedule. Peak allocation on the cycle runs was 3.54 GiB for Muon and 4.22 GiB for AdamW. The [time-to-quality table](crossings.csv) tracks the first observed match of both MXFP8 endpoint metrics that held through the remaining observations.

The six new runs reproduced all 600 initial training records and all 100-step validation means before the intervention. Update 101 diverged on every seed. All optimizer states and training metrics remained finite. The [phase and packing tests](../../../tests/test_situ_scale_cycle.py) exercise the graph transition, eight phases, wraparound, both weight orientations and the independent FP4 error calculation.
