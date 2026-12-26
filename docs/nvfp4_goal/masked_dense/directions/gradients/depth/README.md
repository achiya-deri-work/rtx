# Which SiTU blocks benefit from higher precision?

[Protocol and reproduction](protocol.md) · [Validation by seed](scores.csv) · [Learning and pre-clip norms](trajectory.csv) · [Fixed-state comparisons](replay.csv) · [Random draws](noise.csv) · [Update timing](timing.csv)

**Early blocks dominate the Muon update discrepancy, but changing the last two blocks reduced the gradient discrepancy reaching V and O much more.** The first two blocks were a poor choice for expanding the scale search under Muon. The same choice combined with down-gradient balancing worked better for AdamW. These are exploratory findings on one six-block bidirectional encoder. Keep the default unchanged.

## What reaches the optimizer?

Each measurement compares one step from identical weights, optimizer state, dropout-free forward and training data. The reference uses NVFP4 forward and MXFP8 backward throughout. The diagnostic changes just the SiTU input gradient and gate/up weight gradient to MXFP8, retaining the NVFP4 down weight gradient. Percentages below are relative L2 differences, with medians over 11 late checkpoints per seed and three seeds. The actual FP32 master change includes global clipping and the Muon solver.

| Blocks switched | Raw hidden | V gradient | O gradient | Gate/up update | All hidden updates |
|---|---:|---:|---:|---:|---:|
| None | 20.84% | 18.85% | 19.53% | 39.99% | 37.43% |
| First two | 20.35% | 18.54% | 19.32% | 26.89% | 31.81% |
| Last two | 17.57% | 16.08% | 15.58% | 37.22% | 35.62% |
| All six | 14.51% | 13.97% | 12.20% | 5.38% | 25.20% |

A switch near the head changes the incoming gradient for more of the network. Switching the last two SiTU blocks reduced raw disagreement even in blocks 1–2, from 22.07% to 19.48%. Switching blocks 1–2 themselves reduced it to 20.64%. The earlier switch had a stronger effect on the corresponding gate/up master updates after Muon. All 33 late observations agreed on the direction of improvement over the control for both switches in aggregate hidden gradients and updates.

A second replay kept all GEMMs NVFP4. Replacing only the backward saves in every block with the [six-scale version](../grid/README.md) brought the Muon update difference to 36.64%. Adding [token balancing](../balance/README.md) brought it to 35.07%, with down dW update disagreement falling from 39.56% to 30.64%. This improved agreement at a fixed state. In independent training the combined all-block change gave a small increase in mean native Muon loss.

## Independent learning

The study adds 36 complete training runs and reuses the two existing all-block comparisons and the native control. Each cell averages three seeds at 1,500 updates with 8,192 tokens per update. Validation loss is in nats per masked byte on 157,696 held-out targets. Wins count seeds with strictly lower loss than native NVFP4 training. MXFP8 derivative rows duplicate work. The six-scale rows change the actual forward and backward saves together, with one MLP forward.

| Treatment | AdamW loss | Wins | Muon loss | Wins |
|---|---:|---:|---:|---:|
| NVFP4 control | 0.48820 | — | 0.45065 | — |
| MXFP8 derivatives, first two | 0.48327 | 2/3 | 0.44962 | 2/3 |
| MXFP8 derivatives, last two | 0.48576 | 3/3 | 0.44783 | 2/3 |
| MXFP8 derivatives, all | 0.48759 | 1/3 | 0.44701 | 3/3 |
| Six scales, first two | 0.48752 | 2/3 | 0.45281 | 1/3 |
| Six scales, last two | 0.48941 | 0/3 | 0.44820 | 3/3 |
| Six scales, all | 0.48370 | 2/3 | 0.44883 | 2/3 |
| Six scales plus balancing, first two | 0.48419 | 3/3 | 0.44950 | 2/3 |
| Six scales plus balancing, all | 0.48445 | 2/3 | 0.45093 | 1/3 |

For Muon, the last-two six-scale deltas were −0.00407, −0.00299 and −0.00030. Accuracy rose from 86.279% to 86.394%. The common MXFP8 readout gave a mean improvement of 0.00240 with three wins. On the smaller validation window, all three seeds improved at the final evaluation and two improved on the mean of the last four checks. The native gap to the [fully MXFP8 reference](../../means.csv) remained about 0.01134.

For AdamW, six scales with balancing in the first two blocks gave deltas of −0.00687, −0.00499 and −0.00018. Accuracy rose from 85.224% to 85.405%. Two seeds improved with common MXFP8 evaluation. Changing the last two blocks to six scales alone increased mean native loss by 0.00121. These comparisons do not establish that the optimizer alone caused the difference. The trajectories and optimizer states also differ.

## How much is random?

At each fixed state, repeat the NVFP4 backward and optimizer update with eight fresh random streams. The MXFP8 backward reference reproduced exactly after an RNG change. The table pools the last four sampled checkpoints across three seeds. The first two columns measure disagreement with the MXFP8 backward reference, with a single draw summarized by its root mean squared difference. The final column estimates the fraction of **squared** disagreement that varies across draws, correcting for sample size. See the [estimator](protocol.md) and [individual checkpoints](draws.csv).

| Muon quantity | One draw | Mean of eight vectors | Random share |
|---|---:|---:|---:|
| Raw hidden gradients | 21.07% | 16.73% | 42.0% |
| Nesterov input | 13.71% | 10.87% | 42.3% |
| Newton–Schulz output | 38.34% | 31.90% | 35.1% |
| FP32 master update | 40.15% | 32.06% | 41.4% |
| V update | 35.96% | 32.62% | 20.1% |
| O update | 35.56% | 33.28% | 14.2% |
| Gate/up update | 42.66% | 32.27% | 48.8% |
| Down update | 42.60% | 32.15% | 49.2% |

The original draws on these same four checkpoints gave a median 40.13% master update discrepancy. The 37.43% in the layer table uses 11 late checkpoints. Random-stream variation explained 40.2–41.8% of squared master update disagreement across the 12 late states. At step 1 it explained only 6.2% of raw disagreement but 36.0% after the optimizer. For AdamW the corresponding late master update share was 42.2%, with 9.05% relative disagreement on a single draw and 7.18% on the mean of eight.

Near half the SiTU weight update difference varies between draws, while most of the V and O update difference persists. A change to the random stream alone cannot remove the persistent component. The repeated draws vary signed rotations and rounding together. They do not identify which contributes more. These are conditional single-step estimates at fixed weights and momentum. The averaged update vectors were never applied in training.

## Cost of the single-forward changes

Both HOME RTX 5090s reproduced seed 741 histories through update 524 for every timed arm. Ratios compare interleaved complete training updates, including the optimizer. The final two columns give paired throughput changes versus NVFP4. Each change was slower in all four measured groups on the respective board.

| Treatment | AdamW vs MXFP8 | Muon vs MXFP8 | AdamW vs NVFP4 | Muon vs NVFP4 |
|---|---:|---:|---:|---:|
| NVFP4 control | 1.268× | 1.196× | — | — |
| Six scales, first two | 1.266× | 1.192× | −0.15% | −0.25% |
| Six scales, last two | 1.265× | 1.192× | −0.23% | −0.24% |
| Six scales, all | 1.261× | 1.191× | −0.55% | −0.32% |
| Six scales plus balancing, first two | 1.262× | 1.190× | −0.44% | −0.42% |
| Six scales plus balancing, all | 1.252× | 1.184× | −1.21% | −0.90% |

The last-two Muon candidate recovered about 18% of the native loss gap for 0.24% lower throughput. The paired first-two AdamW treatment recovered about 61% for 0.44% lower throughput. Both selections were made after observing the results. Three seeds on one encoder leave substantial uncertainty about replication. Neither achieved the complete-update target of 1.30×.
