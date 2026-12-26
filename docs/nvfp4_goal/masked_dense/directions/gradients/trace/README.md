# Where D512 gradients diverge

[Interactive block and projection heatmaps](index.html) · [Sampled steps](curve.csv) · [Projections](roles.csv) · [Blocks](layers.csv) · [All-step gradient norms](global.csv) · [Loss interventions](../roles/README.md)

**Muon amplified a change in direction. V and O showed no sustained gradient inflation at fixed weights.** With the same NVFP4 forward, batch, weights and optimizer state, the median relative gradient difference was about 21% at updates 384–1,500. It narrowed to 13% at the Nesterov input and widened to 36% after five Newton–Schulz iterations. The two FP32 update norms were within 1% of one another in the median. AdamW reduced the difference on its own states.

## Which stage changes the gradient?

Each comparison starts at the NVFP4-trained state before an update. It compares the NVFP4 backward to MXFP8 backward on the same NVFP4 forward. Results pool all seven hidden matrices by squared L2 norm before computing ratios. The late column uses the median of 11 per-step medians across seeds. Percentages are relative differences, so 38% means the norm of the difference is 0.38 times the reference norm.

| Stage | Muon step 1 | Muon late | AdamW step 1 | AdamW late |
|---|---:|---:|---:|---:|
| Raw gradients | 14.6% | 20.8% | 14.6% | 16.7% |
| First moment | 14.6% | 7.3% | 14.6% | 7.6% |
| Nesterov input | 14.6% | 12.9% | — | — |
| Newton–Schulz result | 71.3% | 36.1% | — | — |
| Actual FP32 master change | 77.4% | 37.8% | 52.2% | 9.1% |

The late figures here are medians of the per-step three-seed medians in the [curve](curve.csv). The per-seed late medians of the Muon master difference were 37.85%, 37.21% and 36.84%. Muon gradient cosine fell from 0.992 at the Nesterov input to 0.935 at the solver output. The master update includes the logical shape multiplier and decoupled decay. At step 1 the NVFP4 master update was 9.5% larger, but its per-entry RMS was still only about 0.000023. The directional discrepancy early in training should not be interpreted as a corresponding relative change to the weights themselves.

Both optimizers see identical gradients at initialization. By later checkpoints each has followed its own trajectory. The within-Muon change across stages is measured directly. A comparison of late Muon and AdamW values also includes their different learned states.

## Which matrices account for it?

Three-seed Muon diagnostics from 11 sampled updates at steps 384–1,500. Ratios and relative differences are medians over the 33 observations. Shares average each observation's fraction of the total squared difference. They include matrix size and do not assign a fraction of validation loss.

| Weight | Raw norm ratio | Raw difference | Raw share | Nesterov difference | Master difference | Master share |
|---|---:|---:|---:|---:|---:|---:|
| Q | 0.992 | 15.6% | 2.2% | 9.6% | 32.8% | 6.5% |
| K | 0.991 | 15.9% | 2.2% | 9.7% | 30.7% | 5.7% |
| V | 0.984 | 18.9% | 8.1% | 13.2% | 34.0% | 7.2% |
| O | 0.997 | 19.5% | 49.6% | 12.2% | 32.8% | 5.7% |
| Gate | 1.004 | 25.6% | 7.3% | 15.2% | 40.0% | 25.5% |
| Up | 1.003 | 25.1% | 6.9% | 15.1% | 40.0% | 25.6% |
| Down | 1.010 | 27.4% | 23.8% | 16.0% | 39.6% | 23.9% |

O has a large raw gradient in both formats. Its median RMS was 0.001466 for NVFP4 and 0.001473 for MXFP8 backward. V was 0.000618 and 0.000628. The 95th percentiles of the paired norm ratios were 1.004 for O and 0.996 for V. With independently evolved NVFP4-forward models, the same median ratios rose to 1.062 for O and 1.026 for V. Those comparisons include accumulated differences in the model and optimizer.

Changing only the local dW implementation yields 7.2% raw difference at V and 10.2% at O. Changing only the dX path while keeping MXFP8 weight gradients yields 17.6% at V and 17.1% at O. For SiTU, local dW alone gives 22–24% raw difference and 38–39% master difference. The two effects are correlated and their norms do not add.

## How early does it appear?

The largest relative change from the solver is already visible at the first update. Separate NVFP4-forward trajectories with different backward formats have diverged by 0.68% in FP32 weight norm difference before step 12, 10.1% before step 96 and 38.9% before step 384. This accumulated distance depends on the entire training history.

| Block from input | Raw difference | Master difference | Master share |
|---|---:|---:|---:|
| 1 | 22.2% | 53.8% | 33.0% |
| 2 | 21.8% | 46.0% | 25.7% |
| 3 | 21.5% | 36.8% | 17.0% |
| 4 | 21.1% | 28.1% | 9.9% |
| 5 | 20.0% | 23.5% | 6.5% |
| 6 | 16.0% | 26.9% | 8.0% |

Across all 4,500 updates per native format, pre-clip Muon gradient norms had medians 4.61 NVFP4 and 4.63 MXFP8, p95 values 9.75 and 9.83, and maxima 17.98 and 16.11. Both peaks were at seed 741, step 170. Both paths clipped over 99.6% of updates. In the last 300 steps the medians dropped to 3.44 and 3.48. These are full-model norms including the tied embedding and normalization weights. The projection tables exclude those tensors.

[Protocol and reproduction](protocol.md)
