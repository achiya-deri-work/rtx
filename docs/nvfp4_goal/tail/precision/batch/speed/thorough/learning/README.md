# D1024 training quality at equal tokens and equal GPU time

[Interactive curves](index.html) · [Protocol and reproduction](protocol.md) · [All checkpoint pairs](points.csv) · [Late means](late.csv) · [Training timings and memory](runtime.csv)

**NVFP4 reached better loss and accuracy at all 20 measured equal-time comparisons.** It processed 32–33% more targets with Muon and 39–40% more with AdamW. At equal tokens both Muon seeds trailed and AdamW split by seed. Keep MXFP8 as the fixed-data reference.

Each entry averages five held-out evaluations per initialization at reference updates 1,000 through 1,200, then gives both initializations equal weight. Loss is cross-entropy per byte and accuracy is the fraction of correct next bytes. Deltas subtract MXFP8 from NVFP4. Native evaluation runs each model in its own training format.

| Recipe | Budget | Loss MX → NV | Δ loss | Accuracy MX → NV | Δ pp |
|---|---|---:|---:|---:|---:|
| Muon 32K | Equal targets | 0.62345 → 0.63229 | +0.00884 | 80.174% → 79.927% | −0.247 |
| Muon 32K | Equal time | 0.62345 → 0.60385 | −0.01960 | 80.174% → 80.756% | +0.582 |
| AdamW 16K | Equal targets | 0.81403 → 0.82876 | +0.01473 | 74.636% → 74.163% | −0.473 |
| AdamW 16K | Equal time | 0.81403 → 0.75418 | −0.05985 | 74.636% → 76.362% | +1.726 |

## Per-seed results

Both formats ran on the same board within each pair. The speed ratio uses all 1,195 timed updates in the common training stream. At the equal-time endpoint MXFP8 has trained for 1,200 updates including five setup steps. NVFP4 continues with fresh examples until it reaches the same measured training time. The loss and accuracy columns remain five-point means.

| Recipe and seed | Targets/s MX → NV | Speed | NV updates at equal time | Equal targets Δ loss / pp | Equal time Δ loss / pp |
|---|---:|---:|---:|---:|---:|
| [Muon 713](d1024-m32-0.json) | 332,033 → 442,798 | 1.334× | 1,596 | +0.00830 / −0.251 | −0.02091 / +0.610 |
| [Muon 714](d1024-m32-1.json) | 348,797 → 462,261 | 1.325× | 1,587 | +0.00938 / −0.242 | −0.01829 / +0.555 |
| [AdamW 713](d1024-a16-0.json) | 377,967 → 528,833 | 1.399× | 1,674 | −0.00151 / +0.054 | −0.06593 / +1.925 |
| [AdamW 714](d1024-a16-1.json) | 395,818 → 550,375 | 1.390× | 1,665 | +0.03097 / −1.000 | −0.05376 / +1.528 |

The largest absolute time mismatch was below 0.06%. At the last budget, Muon saw 39.32M MXFP8 targets and 52.00–52.30M NVFP4 targets. AdamW saw 19.66M and 27.28–27.43M. Incremental warm peaks fell from 9,988–9,989 to 9,265–9,266 MiB with Muon and from 6,035–6,036 to 5,672 MiB with AdamW.

## Time to the MXFP8 endpoint

For each pair, take the MXFP8 loss and accuracy at update 1,200. Find the first observed NVFP4 evaluation with at least that accuracy and at most that loss, requiring every subsequent observation to meet both thresholds. This is a descriptive check on the sampled checkpoints. The exact crossing between evaluations is unknown.

| Recipe | Seed | MX endpoint s | NV update | NV elapsed s | Time saved |
|---|---:|---:|---:|---:|---:|
| Muon 32K | 713 | 117.93 | 1,396 | 103.03 | 12.6% |
| Muon 32K | 714 | 112.27 | 1,455 | 102.84 | 8.4% |
| AdamW 16K | 713 | 51.80 | 1,200 | 37.02 | 28.5% |
| AdamW 16K | 714 | 49.46 | 1,387 | 41.15 | 16.8% |

## What changes with evaluation precision?

At equal tokens the Muon loss penalty falls from 0.00884 to 0.00618 when the same NVFP4-trained weights run through MXFP8 linears. Evaluating both models in BF16 leaves a 0.00619 gap. Changing the evaluation format recovers about 30% of the native gap. Most of the difference persists in the trained weights.

For AdamW, the equal-target gap falls from 0.01473 to 0.01326 under either common evaluation. The large gap on seed 714 drives the mean. The equal-time advantage survives common BF16 evaluation on both recipes, with loss deltas of −0.02225 for Muon and −0.06122 for AdamW.

## What the experiment covers

Each training pair shared its starting weights and token order. Both 53-update prefixes reproduced their archived tuned controls, including metrics, final state and random state. The Muon solver was reselected per board and shared within the precision pair. One gate/up algorithm choice changed from the earlier short benchmark on GPU 1. Both solvers passed the reference checks. All recorded training and validation metrics were finite. The holdout uses the last 524,288 prediction targets from the same TinyStories file, disjoint from the training stream.

The eight-layer causal decoder uses BF16 attention, QK normalization, FP32 RoPE and fused RMS prenorm. The precision change covers QKV, output, gate/up and down projections in both directions. The two recipes use different batch sizes. Compare formats within each recipe. GPU time includes complete training updates with optimizer and excludes setup, compilation, tuning, validation and I/O. Memory measurements are incremental peaks during warmup and graph capture.

These are two initializations on different boards with a single data order, constant learning rate and correlated checkpoints. Replicate on independent orders and establish width-specific quality margins before changing defaults. The [D512 phase measurements](../directions.md) and routed experts require separate qualification.
