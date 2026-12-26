# Reconstructing the SiTU activation for down dW

[Protocol](protocol.md) · [All seed differences](scores.csv) · [Matched-state replays](replay.csv) · [Local operand measurements](operands.csv) · [Earlier X and weight study](../source/README.md)

**Reconstruction helped five of the six training pairs and still cleared 1.35× MXFP8 in both phases.** It reads the existing BF16 gate/up save and computes the activation in FP32 in the backward packing kernel. Forward, dX, gate and up weight gradients, the rounding stream and every GEMM precision stay unchanged at fixed state. This is an experimental D512 alternative. The gains do not establish parity or justify a default change.

## Learning on the bidirectional encoder

Native cross-entropy in nats per masked byte at 1,500 updates. The extra validation window contains 157,696 targets. Three seeds per optimizer. Each new variant trained independently from the matched initializations. The final row uses the [earlier comparison](../../README.md).

| Backward policy | AdamW loss | Accuracy | Muon + AdamW loss | Accuracy |
|---|---:|---:|---:|---:|
| NVFP4 control | 0.48820 | 85.224% | 0.45065 | 86.279% |
| Smaller down outer scale | 0.48537 | 85.322% | 0.45144 | 86.300% |
| Rebuild activation | 0.48518 | 85.367% | 0.44903 | 86.359% |
| Both changes | 0.48458 | 85.337% | 0.44996 | 86.352% |
| Both plus original X and weights | 0.48778 | 85.249% | 0.44892 | 86.401% |
| MXFP8 backward, NVFP4 forward | 0.47912 | 85.520% | 0.43888 | 86.644% |

Reconstruction alone changed AdamW loss by −0.00388, −0.00095 and −0.00426. Muon changes were −0.00109, −0.00446 and +0.00069. Across the last four original evaluations, reconstruction improved the same counts of three and two seeds. With common MXFP8 evaluation at the final checkpoint, only two AdamW seeds and one Muon seed improved. This is a small study on one training shard.

## Where down dW differs

At fixed training state and identical NVFP4 forward, compare against MXFP8 backward. These percentages are median relative L2 differences over 33 late observations. The FP32 master update includes the full optimizer. No optimizer policy changed.

| Policy | Muon down gradient | Muon down update | Muon all updates | AdamW down update |
|---|---:|---:|---:|---:|
| NVFP4 control | 27.41% | 39.56% | 37.43% | 10.74% |
| Smaller scale | 27.27% | 39.07% | 37.30% | 10.60% |
| Rebuild activation | 26.20% | 38.44% | 37.26% | 9.76% |
| Both | 26.05% | 37.88% | 37.12% | 9.61% |
| Both plus original X and weights | 25.54% | 37.66% | 33.39% | 9.49% |

The [earlier X and weight intervention](../source/README.md) alone reached 33.73% for all Muon updates. Most of that improvement came from gate/up. Rebuilding the down input alone reduced the down update difference at every sampled late state for both optimizers, with a modest effect on the whole model.

## What remains at the operand level?

Separate local probes use the same incoming gradient at learned weights with FP32 references. Medians cover six blocks, four checkpoints and three seeds per optimizer. Each row isolates a different comparison, so the percentages do not add.

| Relative down dW difference | AdamW | Muon + AdamW |
|---|---:|---:|
| Gate/up computation and BF16 save versus FP32 | 10.05% | 15.50% |
| Incoming gradient packing alone | 10.15% | 11.45% |
| Activation packing alone, current | 11.96% | 14.37% |
| Activation packing alone, reconstructed | 8.84% | 12.05% |
| GEMM and BF16 output versus decoded FP32 product | 0.17% | 0.17% |
| Entire local backward against fixed saved values, current | 15.72% | 18.36% |
| Entire local backward against fixed saved values, reconstructed | 13.47% | 16.70% |
| Total against fresh FP32 gate/up, current | 18.70% | 24.05% |
| Total against fresh FP32 gate/up, reconstructed | 16.86% | 22.86% |

The smaller outer scale reduced the fraction of Muon activation scale codes at the normal minimum from 46.5% to 0.020% in the median. It changed the local gradient discrepancy from 18.36% to 18.20%. Counting scale codes alone overstates their effect on dW.

**Early blocks are more sensitive.** For Muon, total local disagreement in blocks 1–6 was 34.4%, 40.8%, 29.0%, 23.2%, 19.0% and 16.4%. Incoming gradient packing alone changed block 2 dW by 22.3% and block 6 by 6.3%. Activation operand errors were close to 12% in both blocks, yet the effect on dW was 24.2% and 10.3%. This suggests checking the sensitivity of the reduction over tokens in the first two blocks. The data do not identify the specific source of that sensitivity.

## Isolated SiTU performance

D512 H1280 at 8,192 tokens. Direct comparison with MXFP8, using 16 full forward/backward replays per sample. Ratios are medians of four paired groups. Times are medians across all samples.

| GPU | MXFP8 forward / backward | Reconstructed NVFP4 forward / backward | Forward | Backward | Combined |
|---|---:|---:|---:|---:|---:|
| [5090 GPU 0](qualify0.json) | 142.5 / 258.8 µs | 81.2 / 190.7 µs | 1.756× | 1.357× | 1.476× |
| [5090 GPU 1](qualify1.json) | 135.5 / 250.6 µs | 77.2 / 182.9 µs | 1.751× | 1.370× | 1.483× |

The lowest backward group was 1.355×. A separate comparison to the current NVFP4 implementation with phases timed in batches measured a backward time cost of about 4.0% on [GPU 0](gpu0.json) and 3.5% on [GPU 1](gpu1.json). Forward remained within 0.2%. The full intervention cost about 5–6% in backward. The isolated ratios do not measure complete training throughput or peak memory.

## Complete training step

Both boards reproduced all 524 seed-741 update records for all four variants. The times include training metrics. Validation and setup are outside the measured windows. The graph uses the frozen learning-study schedules, including grouped Muon when applicable. Ratios are computed within paired groups.

| Optimizer | MXFP8 | NVFP4 control | Reconstructed NVFP4 | Control / MXFP8 speed | Reconstructed / MXFP8 speed |
|---|---:|---:|---:|---:|---:|
| [AdamW](update0.json) | 6.458 ms | 5.081 ms | 5.152 ms | 1.270× | 1.254× |
| [Muon + AdamW](update1.json) | 8.141 ms | 6.799 ms | 6.865 ms | 1.196× | 1.185× |

Reconstruction cost 1.33% and 0.84% in throughput respectively, losing in every paired group. The full intervention reached 1.253× and 1.182×. No variant reached the 1.30× whole-update target. The separate optimizer and compiler experiments use different setups and cannot be combined with these numbers by multiplying speedups.

The incremental allocation peak at setup changed from 1,147.7 to 1,126.0 MiB on AdamW and from 1,002.4 to 974.0 MiB on Muon. Resident allocations moved from 360.0 to 365.6 MiB and from 218.0 to 215.3 MiB. These values depend on setup order. They do not establish a standalone peak VRAM reduction. Keep reconstruction experimental while investigating the larger early-block disagreement.
