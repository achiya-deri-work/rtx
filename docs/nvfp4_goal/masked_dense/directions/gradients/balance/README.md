# Why SiTU down gradients differ in D512

[Protocol and formulas](protocol.md) · [Per-operand measurements](operands.csv) · [Block traces](blocks.csv) · [Optimizer stages](replay.csv) · [Validation scores](scores.csv) · [Training norms](norms.csv)

**The 16-token rotation mixes rows with very different activation and gradient magnitudes.** Scaling the two operands reciprocally before rotation reduced local down dW error at every learned observation. The improvement shrank as it passed through the complete backward path and optimizer. The three-seed loss results support keeping this as an experiment.

## Where the error enters

The same frozen forward and incoming gradient give these median relative L2 errors. The first three columns use decoded NVFP4 operands, undo the rotation and compare at three stages of summation. The last two compare actual GEMM outputs with a local FP32 reference on the same batch. The balanced column uses the scaling screen. Each cell pools four learned checkpoints across three seeds.

| Optimizer and block | Before summing | Within samples | Full batch | Native GEMM | Balanced GEMM |
|---|---:|---:|---:|---:|---:|
| AdamW 1 | 38.5% | 35.7% | 33.0% | 33.0% | 10.8% |
| AdamW 2 | 20.4% | 20.6% | 19.1% | 19.1% | 11.8% |
| AdamW 6 | 14.5% | 14.1% | 12.7% | 12.7% | 9.5% |
| Muon 1 | 29.0% | 29.4% | 26.4% | 26.4% | 11.0% |
| Muon 2 | 35.7% | 35.1% | 33.0% | 33.0% | 11.4% |
| Muon 6 | 13.0% | 12.8% | 12.1% | 12.1% | 10.0% |

Batch summation generally reduced relative error here. Restoring the exact mean component of each 16-token group only lowered the Muon block 2 median to 32.3%. The [row mismatch statistic](protocol.md) correlated with native product error across the 72 learned observations per optimizer (AdamW r = 0.975, Muon r = 0.982). These observations share checkpoints and a held batch.

The screen uses one peak per incoming gradient row and the existing activation scale bytes. Multiply each row of the gradient by f and divide the corresponding activation row by f before rotation. This preserves each exact outer product. Balancing with only one side's peak gave 16.6% or 17.1% in Muon block 2. Using both gave 11.4%. In the fused CuTe implementation the scale travels with the signed transpose and the original dX operand stays unchanged.

## How much reaches the optimizer?

At identical training states, compare a full NVFP4 backward against MXFP8 backward on the same NVFP4 forward. This comparison includes changes in gradients arriving from later layers. The last column uses the fused balanced kernel in every block. Medians cover 33 paired updates at steps 384–1,500 per optimizer. All rows improved in 33 of 33 comparisons.

| Stage | Native | Balanced |
|---|---:|---:|
| Muon down raw dW | 27.41% | 23.09% |
| Muon down Nesterov input | 15.98% | 13.60% |
| Muon down Newton–Schulz output | 39.54% | 31.75% |
| Muon down FP32 update | 39.56% | 31.77% |
| Muon all hidden FP32 updates | 37.43% | 35.89% |
| AdamW down raw dW | 22.42% | 18.13% |
| AdamW down FP32 update | 10.74% | 9.56% |
| AdamW all hidden FP32 updates | 9.06% | 8.75% |

The Muon down update cosine rose from 0.922 to 0.950. Its median norm ratio stayed within 0.04% of 1. Early blocks accounted for the largest changes. Block 1 down update error fell from 57.83% to 45.67%, and block 2 from 47.54% to 35.64%. The [complete trace](../trace/README.md) shows why V and O alone cannot account for the gap. The gate and up matrices remain the largest combined contributors to Muon update error.

## Training and stability

Each intervention trained independently to 1,500 updates on three seeds per optimizer. Mean native loss is in nats per masked byte on 157,696 additional targets. The last row reuses the [matched backward reference](../README.md). The bidirectional attention core remains BF16.

| Down dW intervention | AdamW loss | Accuracy | Muon + AdamW loss | Accuracy |
|---|---:|---:|---:|---:|
| NVFP4 control | 0.48820 | 85.224% | 0.45065 | 86.279% |
| First two blocks | 0.48539 | 85.318% | 0.45209 | 86.250% |
| Last two blocks | 0.48643 | 85.271% | 0.45188 | 86.290% |
| All six blocks | 0.48537 | 85.311% | 0.44884 | 86.329% |
| MXFP8 backward throughout | 0.47912 | 85.520% | 0.43888 | 86.644% |

All-block balancing helped two of three seeds for each optimizer under native evaluation. The paired Muon changes were −0.00336, −0.00243 and +0.00034. With a common MXFP8 evaluator, all three Muon seeds improved. First-two-only helped every AdamW seed, while Muon seed 743 regressed by 0.00700 and reversed the mean. The last-two-only Muon result changed sign across validation windows. These results do not establish parity or a general layer-selection rule.

Every training run finished with finite histories and optimizer states. The global pre-clip Muon norm had median 4.61 and p95 9.75 in the control, versus 4.56 and 9.84 with balancing. Both clipped about 99.7% of steps. The difference in update direction remains much more visible than a change in scale.

## Cost on the two HOME RTX 5090s

| Board and optimizer | SiTU forward vs MXFP8 | Backward | F+B | Control step vs MXFP8 | Balanced step vs MXFP8 | Balanced step vs control |
|---|---:|---:|---:|---:|---:|---:|
| GPU 0 AdamW | 1.761× | 1.314× | 1.444× | 1.269× | 1.259× | 0.992× |
| GPU 1 Muon | 1.751× | 1.329× | 1.451× | 1.195× | 1.188× | 0.995× |

[Isolated GPU 0](direct_adamw.json) · [Isolated GPU 1](direct_muon.json) · [AdamW updates](updates_adamw.json) · [Muon updates](updates_muon.json)

The direct comparison uses the archived D512 schedules, with compiled forward and backward graphs. The balanced backward missed the 1.35× target on both boards. Complete step timing includes all layers and the optimizer through update 524 of seed 741. Training with this backward gave up 0.79% and 0.53% of throughput versus the unmodified NVFP4 control. Keep the control as the default. A useful next diagnostic would isolate gate and up dW at the same states and check the propagated dX path separately.
