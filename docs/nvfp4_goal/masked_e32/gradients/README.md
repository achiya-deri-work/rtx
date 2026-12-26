# What changes in balanced E32 backward?

[Interactive comparison](index.html) · [Experiment design](protocol.md) · [Validation by seed](seeds.csv) · [Matched updates](stages.csv) · [Depth](blocks.csv) · [Expert distribution](experts.csv) · [V spikes](spikes.csv)

**The largest immediate correction made learning worse.** Replacing only routed expert weight gradients cut the late relative update difference roughly in half. It raised validation loss in all six comparisons. Replacing the entire backward path improved all six, including when scoring both weight sets with the same MXFP8 evaluator.

## Which change improves validation?

These 48 runs train from initialization on the same ordered inputs for 1,500 updates. Each row averages seeds 741–743 on a separate 157,696-target window of masked TinyStories bytes. This larger window differs from the [original 19,712-target study](../per_sample/README.md). The controls reproduced all 18,000 original training records and all five checkpoint evaluations per run. Every variant completed with finite state. No production setting changed.

| MXFP8 scope | AdamW loss | Accuracy | Wins | Muon loss | Accuracy | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Forward and backward | 0.46687 | 85.85% | 3/3 | 0.43158 | 86.90% | 3/3 |
| None | 0.47795 | 85.55% | — | 0.44403 | 86.48% | — |
| All backward | 0.46740 | 85.87% | 3/3 | 0.43455 | 86.85% | 3/3 |
| Routed dW | 0.48248 | 85.38% | 0/3 | 0.44828 | 86.41% | 0/3 |
| All dW | 0.48142 | 85.47% | 1/3 | 0.44222 | 86.59% | 2/3 |
| All dX and score gradients | 0.46967 | 85.78% | 3/3 | 0.44253 | 86.53% | 2/3 |
| O dX | 0.47339 | 85.67% | 2/3 | 0.44157 | 86.63% | 3/3 |
| Score gradients | 0.48070 | 85.45% | 1/3 | 0.44288 | 86.54% | 2/3 |

Wins count lower native loss against standard NVFP4 under the same optimizer. dW updates weights. dX sends information to the preceding computation. Score gradients reach the router through selected Sinkhorn values.

- **Full backward** recovered 95% of the AdamW loss gap and 76% of the Muon gap. Mean changes were −0.01055 and −0.00947 nats per target, with paired sample standard deviations of 0.00768 and 0.00260. With common MXFP8 evaluation the resulting means were 0.46516 and 0.43102. The all-MXFP8 training means were 0.46687 and 0.43158. Three seeds cannot establish equivalence.
- **The two gradient directions interact.** For Muon, switching all dW alone improved mean loss by 0.00180 and switching dX and score gradients alone by 0.00149. Switching both together improved loss by another 0.00618 beyond their summed individual gains. The excess improvements were 0.00918, 0.00455 and 0.00482. See [paired interactions](interactions.csv). These interventions include the local recomputation that produces the derivative. They do not isolate individual quantizer errors.
- **Routed dW alone** raised loss by 0.00452 with AdamW and 0.00425 with Muon. All six also worsened under common evaluation and on the average of the final two original evaluations. Restoring all input and score gradients helped AdamW across both windows. Muon needed both directions for a consistent gain in this matrix.
- **O dX alone** reduced Muon loss by 0.00245 on the large window. On the smaller original window averaged across steps 1,128 and 1,500 it raised mean loss by 0.00313, with all three seeds reversing sign. This comparison changes the validation examples and checkpoint averaging. The early V spike count alone cannot justify a change to the kernel.

The diagnostic computes both local paths to preserve the NVFP4 forward and select derivatives independently. It provides no throughput estimate for a single-pass implementation. Keep the optimizer recipes and defaults unchanged. [Summary including paired dispersion](summary.csv) · [Original checkpoint window](curves.csv)

## What happens between raw gradients and optimizer updates?

Each comparison starts at the same NVFP4 state with identical expert assignments, routing weights, upstream objective, mask and random stream. Only local backward rules change. The reference uses MXFP8 derivatives throughout. The differences are relative L2 norms across the hidden matrices. Late values are medians over 33 observations per optimizer from steps 384–1,500.

| Optimizer | Raw | Clipped | First moment | Nesterov | FP32 update | Update norm ratio | BF16 weight change |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 15.81% | 15.86% | 7.30% | — | 11.48% | 0.9981× | 24.67% |
| Muon + AdamW | 18.60% | 18.65% | 6.75% | 11.88% | 36.71% | 1.0011× | 50.25% |

Global clipping barely affects the relative discrepancy. The first moment attenuates it. The change grows between Muon's Nesterov input and the actual master update, with almost identical update magnitudes. Rounding to BF16 makes the differences in individual visible steps larger. The denominator is the size of a single weight update.

## Which matrices account for the change?

For Muon the output projection accounts for 56.9% of the squared raw gradient difference and only 2.2% of the squared master update difference. V and O have slightly smaller raw norms with NVFP4 at fixed weights. The shared expert has the largest relative update difference among the three major groups. The routed experts account for most of the total, roughly in proportion to their share of reference update energy.

| Muon group | Raw norm ratio | Raw difference | Update difference | Squared difference share | Reference update energy |
|---|---:|---:|---:|---:|---:|
| Attention projections | 0.988× | 17.17% | 32.34% | 9.80% | 12.67% |
| V | 0.980× | 17.25% | 34.05% | 2.89% | 3.37% |
| O | 0.990× | 17.45% | 32.84% | 2.21% | 2.71% |
| Shared SiTU | 1.005× | 25.52% | 42.52% | 11.52% | 8.90% |
| Routed SiTU | 0.989× | 21.85% | 36.76% | 78.68% | 78.42% |
| Routed gate | 0.985× | 20.04% | 36.03% | 25.04% | 26.23% |
| Routed up | 0.985× | 19.78% | 36.28% | 25.50% | 26.38% |
| Routed down | 0.992× | 23.30% | 38.14% | 28.13% | 25.81% |

V and O are subsets of attention. Gate, up and down are subsets of routed SiTU. The first two blocks' routed experts alone contribute 54.5% of the squared discrepancy across all hidden matrices. Within each group of 32 experts the four largest contributors typically account for 19–21% of the discrepancy, so a few expert IDs cannot explain the result.

**AdamW behaves differently.** The routed down projections account for 54.5% of the squared update difference at 25.6% of reference energy. The first block's routed down projections alone account for 25.3% of total disagreement. Their relative update difference reaches 27.8% there, compared with 12.6% for gate and 11.1% for up.

## Which backward switch helps a single step?

Each row uses the native NVFP4 forward and supplies only the specified derivatives from MXFP8. The hidden and router columns compare each actual FP32 master update with the all-MXFP8 backward reference. The router always uses AdamW. Counts show early V-head gradient norms over 1.10× reference in 1,440 observations per optimizer through update 64.

| MXFP8 derivatives | Muon hidden | Muon router | Muon spikes | AdamW hidden | AdamW router | AdamW spikes |
|---|---:|---:|---:|---:|---:|---:|
| None | 36.71% | 6.85% | 273 | 11.48% | 4.12% | 237 |
| Routed weight gradients | 18.63% | 6.85% | 273 | 5.10% | 4.13% | 237 |
| All weight gradients | 9.34% | 6.84% | 283 | 3.84% | 4.12% | 244 |
| All input and score gradients | 36.03% | 0.02% | 0 | 10.99% | 0.01% | 0 |
| O input gradient | 36.66% | 6.64% | 0 | 11.43% | 3.99% | 0 |
| Selected routing scores | 36.83% | 3.57% | 272 | 11.48% | 2.33% | 236 |

Changing only the O input gradient removes every measured early V spike. This agrees with the [dense O operand experiment](../../masked_dense/directions/gradients/output/README.md). The E32 experiment changes both O input-gradient operands together. It cannot isolate which one causes the E32 spikes.

Restoring all input and selected-score derivatives gives identical raw router gradients. Small changes to global clipping account for the remaining router update discrepancy. Restoring the selected-score derivative alone removes roughly half the router discrepancy. It has little effect on the aggregate hidden update.

## The first update has a different signature

At the common initialization the raw hidden gradient difference was 13.2% in both optimizers. The [time series](timeline.csv) measures medians across the same three seeds at each sampled step. For Muon, the norm ratio and the direction both move sharply in the first few steps.

| Muon update | Relative difference | Norm ratio | Cosine | MXFP8 derivative update L2 | NVFP4 derivative update L2 |
|---|---:|---:|---:|---:|---:|
| 1 | 108.34% | 1.217× | 0.542 | 0.1355 | 0.1649 |
| 2 | 84.54% | 1.094× | 0.677 | 0.1524 | 0.1668 |
| 4 | 68.83% | 1.052× | 0.776 | 0.1603 | 0.1686 |
| 8 | 57.57% | 1.033× | 0.840 | 0.1737 | 0.1798 |
| 64 | 54.15% | 1.020× | 0.857 | 0.2702 | 0.2758 |

The two vectors being compared at step 1 have a difference of L2 norm 0.1468. This exceeds the reference step length while remaining small relative to the model parameters. The routed matrices had a 1.303× norm ratio and 0.444 cosine, compared with 1.012× and 0.803 for attention. Restoring only routed dW brought the whole hidden update to 1.019× and 59.0% relative difference. Restoring O input gradients alone left it at 1.216× and 107.5%. In AdamW the initial ratio was 0.998× with a 48.1% relative difference.

## Does one changed update alter routing?

All alternatives agreed on the original forward. For the next batch we compared the expert sets after a single changed update against those after an all-MXFP8 backward update. The network still used NVFP4 forward on the next batch. A token-block counts as changed when any of its four expert choices differs. Slot loss measures the fraction of the four choices replaced, ignoring order. The table shows medians over the sampled states. [All routing measurements](routing.csv) · [Summary by block and phase](next.csv)

| Single update | AdamW changed token-blocks | AdamW slots lost | Muon changed token-blocks | Muon slots lost |
|---|---:|---:|---:|---:|
| First, standard NVFP4 | 33.22% | 9.13% | 34.13% | 9.63% |
| First, MXFP8 routed dW | 33.52% | 9.23% | 34.18% | 9.64% |
| First, MXFP8 score derivative | 21.16% | 5.69% | 18.07% | 4.77% |
| First, MXFP8 dX and score derivatives | 19.35% | 5.28% | 15.14% | 4.03% |
| Late, standard NVFP4 | 11.05% | 2.85% | 12.28% | 3.24% |
| Late, MXFP8 routed dW | 11.20% | 2.88% | 12.03% | 3.22% |
| Late, MXFP8 score derivative | 11.23% | 2.89% | 12.00% | 3.22% |
| Late, MXFP8 dX and score derivatives | 10.66% | 2.73% | 11.84% | 3.15% |

The first update is sensitive to score gradients. Changing routed dW alone removes most excess Muon step magnitude and barely changes routing disagreement. In the late window the discrepancy in selected slots increases from block 1 to block 6, from 0.80% to 4.46% for AdamW and 1.16% to 4.85% for Muon. Small discrepancies upstream can affect the discrete choice downstream. These measurements compare a single update and cannot establish that the routing changes harm learning.

## Why are some fully loaded experts getting zero gradients?

All 32 experts had 1,024 slots in every block. The [supervision counts](targets.csv) tell a different story. In the final block, 591 of 960 early AdamW observations and 667 of 960 early Muon observations had no masked position among those slots. Every such observation had zero raw gate, up and down gradients under both backward paths. Every expert with a masked position had nonzero gradients. This agreement held across all 25 sampled updates on all six trajectories.

In this last block only masked positions supply an arriving loss derivative to the tokenwise expert output. Earlier blocks can also receive gradients through the attention layers that follow. Late in training just two of 1,056 last-block expert observations per optimizer lacked any target. This behavior depends on the masked-byte task. It supplies no evidence of quantization underflow.
