# Does V explain the Muon training gap?

[Follow-up with NVFP4 products](../selective_dy/README.md) separates the contribution of each backward operand and tests dX and dW packing in independent training runs.

[Training dashboard](index.html) · [Muon replay](solver.html) · [Protocol](protocol.md) · [Training summaries](summary.csv) · [Individual seeds](seeds.csv) · [Conditional effects](effects.csv)

**O had the strongest effect on validation loss among the three attention weight-gradient switches.** Restoring V alone nearly halved the V update discrepancy, but raised mean loss with both optimizers. The [early V norm spikes](../projections/README.md) came through O's input derivative. Here we held that derivative fixed while testing weight gradients.

## Training results

We trained 30 new bidirectional E32 models and used 24 existing controls. All used RMS prenorm, QK RMSNorm, the same 8,192 positions per update, fixed optimizer recipes, 1,500 updates and seeds 741–743. Each switch restores only the named weight gradients to MXFP8 in all six blocks. The forward path, gradients flowing between layers and SiTU keep their NVFP4 rules. The full MXFP8 control changes all three.

Loss is in nats per hidden byte. Δ compares each result to standard NVFP4 on 157,696 held-out targets. Negative changes are better. Wins count seeds improving on NVFP4.

| MXFP8 scope | AdamW loss | Δ | Wins | Muon loss | Δ | Wins |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.47795 | — | — | 0.44403 | — | — |
| Q + K | 0.48428 | +0.00633 | 0/3 | 0.44597 | +0.00195 | 1/3 |
| V | 0.48347 | +0.00551 | 1/3 | 0.44492 | +0.00089 | 2/3 |
| O | 0.48370 | +0.00575 | 1/3 | 0.44132 | −0.00271 | 3/3 |
| Q + K + V | 0.48515 | +0.00719 | 0/3 | 0.44345 | −0.00058 | 2/3 |
| Q + K + O | 0.48265 | +0.00470 | 1/3 | 0.43932 | −0.00470 | 3/3 |
| V + O | 0.48299 | +0.00503 | 0/3 | 0.44277 | −0.00126 | 1/3 |
| Q + K + V + O | 0.47948 | +0.00153 | 1/3 | 0.43865 | −0.00537 | 3/3 |
| Full MXFP8 | 0.46687 | −0.01109 | 3/3 | 0.43158 | −0.01244 | 3/3 |

**O was the most consistent contributor with Muon.** Adding O dW improved 11 of 12 comparisons across the four settings of QK and V. These comparisons share three seeds. Averaging across the four settings within each seed gave a mean change of −0.00407 for O, −0.00141 for QK and −0.00021 for V. O was the only switch for which all four conditional mean changes were favorable, including under the common MXFP8 evaluator. [All paired effects](contrasts.csv)

**The switches interact.** QK alone raised mean Muon loss by 0.00195. Adding QK once O was already switched lowered it by 0.00199. QK and O together captured 88% of the improvement from switching all four projections. Adding V there improved the mean by a further 0.00067, with a regression on seed 743. V alone raised mean loss despite two small wins because seed 742 regressed by 0.00479.

**The validation window matters.** All four projection switches together recovered 43% of the Muon gap to full MXFP8. With a common MXFP8 evaluator, the gain over NVFP4 remained 0.00500. On the smaller window averaged over steps 1,128 and 1,500 it shrank to 0.00028. This comparison changes both examples and checkpoint averaging. With AdamW, all seven interventions increased mean loss on all three measures. [Checkpoint scores](checks.csv)

## Where the disagreement changes

The same-state comparisons use full MXFP8 backward on the NVFP4 forward as reference. Values are median relative L2 differences over 33 late observations per optimizer. Switching just V dW lowered Muon's V master update discrepancy from 34.05% to 17.52%. O barely moved. Switching O dW alone lowered its own discrepancy from 32.84% to 13.94%. Switching all attention dW lowered the pooled attention discrepancy from 32.34% to 14.17%, while the overall hidden update discrepancy moved from 36.71% to 35.20%. Expert matrices dominate the overall norm. [All stages and groups](stages.csv)

The next comparison uses the two broader interventions from the [original E32 study](../gradients/README.md). The dX arm restores all input and selected-score gradients, which changes the gradients arriving at the weight products. The dW arm restores all linear weight gradients. Global clipping couples the matrices. Every comparison holds the pre-update state and the routing decisions fixed.

| Stage | V native | V with MX dX | V with MX dW | O native | O with MX dX | O with MX dW |
|---|---:|---:|---:|---:|---:|---:|
| Raw gradient | 17.25% | 7.14% | 15.88% | 17.45% | 10.26% | 14.52% |
| After clipping | 17.21% | 7.14% | 15.93% | 17.53% | 10.26% | 14.55% |
| First moment | 7.24% | 3.00% | 6.72% | 6.38% | 3.72% | 5.34% |
| Nesterov | 12.48% | 5.08% | 11.53% | 11.19% | 6.54% | 9.35% |
| FP32 master update | 34.05% | 30.38% | 17.53% | 32.84% | 30.43% | 13.94% |

For both V and O, the dX intervention was closer at the Nesterov input in all 33 late states. The dW intervention was closer after Muon in all 33 states. For AdamW the V update comparison split 19 to 14 in favor of dW. [Broad derivative switches](paths.csv)

**Depth changes the balance.** In the first block, the V update difference fell from 51.04% to 19.22% with MXFP8 dW, versus 48.99% with MXFP8 dX. In the last block the ordering reversed. The native 21.32% fell to 16.94% with dW and 14.12% with dX. O favored dW in all six blocks. These local comparisons cannot determine which layers need protection for learning. [Block breakdown](depth.csv)

## Which Muon iteration changes the ranking?

For the 33 late states, the comparison below starts from the measured BF16 Nesterov inputs and runs Newton–Schulz in FP32. Each value is the median relative L2 difference from the same solve using MXFP8 backward. The measured row is the actual training step with weight decay and learning rate factored out. This accounts for the small difference from the master-update row above.

| Stage | V with MX dX | V with MX dW | O with MX dX | O with MX dW |
|---|---:|---:|---:|---:|
| Nesterov | 5.08% | 11.53% | 6.54% | 9.35% |
| Normalized | 4.85% | 11.38% | 6.41% | 8.92% |
| Iteration 1 | 6.98% | 10.38% | 6.90% | 8.40% |
| Iteration 2 | 9.89% | 10.99% | 8.48% | 8.55% |
| Iteration 3 | 15.44% | 13.15% | 13.37% | 9.75% |
| Iteration 4 | 24.39% | 15.91% | 21.14% | 11.15% |
| Iteration 5 | 30.09% | 16.91% | 30.18% | 13.36% |
| Measured | 30.38% | 17.53% | 30.42% | 13.94% |

**By the third iteration dW was closer in every late state for both projections.** A few states crossed earlier. After iteration two, dW was closer in 3/33 V observations and 14/33 O observations. The same reversal in the FP32 calculation makes solver rounding an unlikely primary cause. [Median results](solver.csv) · [Individual states](states.csv)

### What if only the weak directions were wrong?

For each logical matrix we took the reference Nesterov input and split the input error into two orthogonal components. The leading left singular directions of the reference explain at least 99% of its squared norm. The remaining directions are the low-energy set. We added each error component separately to the reference, renormalized and reran all five iterations in FP32. The table shows **squared** error fractions for standard NVFP4. Each column is a separate median.

| Group | Input error in low-energy set | Final error retained with only leading error | Final error retained with only low-energy error |
|---|---:|---:|---:|
| V | 57.1% | 5.54% | 94.63% |
| O | 69.5% | 3.13% | 97.29% |

With the propagated gradients restored, keeping only the low-energy component still reproduced 96.55% of V and 97.38% of O squared disagreement. This identifies an amplification mechanism in the solve. It does not establish that disagreement in these directions causes the same fraction of validation loss. The artificial intervention needs the MXFP8 reference and cannot serve as a practical training correction. [All subspace interventions](subspaces.csv)

## Decision

Keep the optimizer and precision defaults unchanged. For the next numerical comparison, prioritize joint O and QK packing and measure both derivative directions. O is the strongest dW target here. The [earlier dX and dW comparison](../projections/README.md) showed an AdamW gain from changing both derivatives together. V-only protection and using raw gradient error to rank changes both look unreliable. The [two-choice packer](../../projection_dy/README.md) still leaves a fixed-token gap. These diagnostic runs establish no speedup.

The initial solver diagnostic used a different grad mode at validation. Its final validation check failed despite matching all training records. We discarded that attempt, used the original grad-enabled validation for all three seeds and required the exact original scores. The archive contains only verified trials.
