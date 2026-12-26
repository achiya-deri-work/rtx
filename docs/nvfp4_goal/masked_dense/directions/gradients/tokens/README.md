# Shorter token rotations in SiTU backward

[Experiment and reproduction](protocol.md) · [Means](summary.csv) · [Individual runs](seeds.csv) · [Validation checks](curves.csv) · [Complete updates](groups.csv) · [At matched training time](clock.csv) · [Matched gradients](replay.csv)

**Shorter rotations reduced SiTU update disagreement consistently.** Paired signs alone improved all three AdamW seeds. Four-token rotations gave the lowest mean Muon loss. Both still trail MXFP8 on native loss at equal tokens.

## Fixed data

Train the six-block D512 bidirectional encoder for 1,500 updates of 8,192 positions using each of three matched seeds. Every NVFP4 run keeps the same forward, input-gradient rule, MS-EDEN correction, 4/6 partner fit and stochastic scale rounding. Change how many consecutive tokens the two SiTU dW operands mix before quantization. All spans still use one scale per 16 values. Span 1 applies paired signs without token mixing. Span 16 is the existing NVFP4 transform. MXFP8 changes all four linears in both directions.

The table gives mean native loss in nats per masked byte, native accuracy, loss with the common MXFP8 evaluator and complete-update throughput relative to MXFP8. Both evaluation formats use the same 157,696 held-out targets.

| Training | AdamW loss | Accuracy | Common | Speed | Muon loss | Accuracy | Common | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MXFP8 | 0.48164 | 85.431% | 0.48164 | 1.000× | 0.43686 | 86.695% | 0.43686 | 1.000× |
| Span 16 | 0.48820 | 85.224% | 0.48539 | 1.299× | 0.45065 | 86.279% | 0.44559 | 1.216× |
| Span 8 | 0.48631 | 85.333% | 0.48307 | 1.296× | 0.44944 | 86.343% | 0.44456 | 1.215× |
| Span 4 | 0.48653 | 85.297% | 0.48395 | 1.296× | **0.44837** | 86.350% | 0.44331 | 1.216× |
| Span 2 | 0.48414 | 85.386% | 0.48106 | 1.296× | 0.44944 | 86.362% | 0.44319 | 1.215× |
| Span 1 | **0.48397** | 85.326% | 0.48153 | 1.297× | 0.44978 | 86.295% | 0.44385 | 1.217× |

AdamW span 1 improved the three native losses by 0.00912, 0.00102 and 0.00256. Its mean gain recovered 64.5% of the native loss gap. Span 2 scored slightly better on the common evaluator and on the smaller validation window. Muon span 4 improved two seeds by 0.00233 and 0.00549 and regressed one by 0.00098. It recovered 16.5% of the native gap. Span 2 had the best common score for Muon as well. The small differences between the shorter spans do not establish their ranking.

The complete-update speed of every shorter span stayed within 0.3% of span 16. None reached 1.30× MXFP8 on the aggregate measurement. Maximum incremental setup peaks across the NVFP4 arms were 1,145 MiB for AdamW and 992 MiB for Muon. The MXFP8 controls used 1,309 and 1,153 MiB. The average of per-seed median pre-clip norms ranged from 1.248 to 1.253 for NVFP4 AdamW and 4.554 to 4.609 for NVFP4 Muon. All 12 MXFP8 and span-16 control histories reproduced exactly.

## What reached the optimizer

Replay each sampled update from exactly the same span-16 state, preserving the NVFP4 forward. Compare SiTU gradients and FP32 master changes against MXFP8 backward. Report median relative L2 discrepancies across the 11 late observations per seed. The last two columns show the norm of the discrepancy in singular directions 129–512 divided by the corresponding discrepancy at span 16, using the [reference basis](../spectrum/README.md).

| Token span | AdamW raw | AdamW update | Muon raw | Muon update | AdamW tail ratio | Muon tail ratio |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 20.45% | 10.05% | 26.71% | 39.65% | 1.000 | 1.000 |
| 8 | 20.18% | 9.97% | 26.30% | 39.33% | 0.991 | 0.990 |
| 4 | 19.81% | 9.85% | 25.94% | 38.89% | 0.980 | 0.979 |
| 2 | 19.46% | 9.74% | 25.60% | 38.38% | 0.965 | 0.967 |
| 1 | 19.15% | 9.66% | 25.35% | 37.93% | 0.952 | 0.956 |

Each shorter span reduced both raw and master discrepancies against span 16 at all 33 late observations per optimizer. These observations share training trajectories. The raw QKV, O and embedding gradients matched exactly across all five spans on all 96 sampled states. The smaller mixing block changes how much token information is shared before quantization. Its effect persists with unchanged scale-group size, saved activations and gradient propagation.

Muon down dW benefited most. Its master discrepancy fell from 39.56% to 36.15% with signs alone. Gate fell from 39.97% to 39.12% and up from 40.02% to 39.00%. In the first two blocks the combined SiTU discrepancy fell from 52.59% to 50.19%. In the last two it fell from 27.76% to 25.99%. These reductions leave substantial directional error.

The one-step ranking and the loss ranking differ. For Muon, span 1 had the lowest update discrepancy and span 4 the best mean native loss. Use the single-step metric to identify opportunities and validate learning independently.

## Equal training time

At the measured cost of the 1,488 updates after warmup, MXFP8 reached steps 1,157–1,162 for AdamW and 1,235–1,239 for Muon, depending on seed and span. Each score comes from replaying the exact MXFP8 trajectory and evaluating the corresponding checkpoint on the larger window. The estimate uses steady training time and excludes compilation, evaluation and setup.

| Optimizer and span | NVFP4 loss at 1,500 | MXFP8 at estimated budget | Loss difference | Accuracy difference |
|---|---:|---:|---:|---:|
| AdamW 16 | 0.48820 | 0.54905 | −0.06085 | +1.72 pp |
| AdamW 1 | 0.48397 | 0.54872 | −0.06475 | +1.82 pp |
| Muon 16 | 0.45065 | 0.47382 | −0.02316 | +0.58 pp |
| Muon 4 | 0.44837 | 0.47477 | −0.02640 | +0.67 pp |

All five NVFP4 spans beat the corresponding time-budget MXFP8 loss in all six optimizer and seed pairs. Even span 16 did so. The speed of the existing NVFP4 stack explains most of this advantage. Using the slowest NVFP4 span to choose one MXFP8 checkpoint per seed preserved the mean advantage for every configuration. The two training lengths use the same learning-rate schedule.

## Decision

Keep the existing defaults. Shortening the dW rotation is a numerical option with little effect on whole-step timing. A useful follow-up would combine the change with [nearest rounding of SiTU scales](../streams/README.md) and check whether the gains survive at D1024. Keep the dX transform and attention precision fixed. Select the numerical policy by training evidence before tuning implementation choices within that policy.
