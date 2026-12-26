# Which attention gradients matter on E32?

[Interactive gradient and loss comparison](index.html) · [Protocol](protocol.md) · [Results by seed](seeds.csv) · [Matched gradient probes](local.csv) · [Timing](timings.csv)

[Follow-up on V versus QK and O](../v_weight/README.md) separates the V weight gradient within the fused QKV tensor. O gave the largest average improvement under Muon.

## Where the gradients change

For this six-block bidirectional encoder, the early V spikes originate upstream at the O projection. If the attention result is A = P V and the projection is Y = A Wᵀ, then dA = dY W and dV = Pᵀ dA. Changing only O dX changes dA. Changing only O dW leaves this feedback path intact.

At identical states we counted **237 AdamW and 273 Muon V head instances** above 1.10 times the MXFP8 backward norm in 1,440 observations each through step 64. Changing O dX to MXFP8 removed every crossing. Changing O dW left every count unchanged. Both V norms declined during the spike period. In the [Muon timeline](../gradients/timeline.csv), the reference fell from 0.543 at step 1 to 0.106 at step 32, and NVFP4 fell from 0.549 to 0.120. No native head crossed the threshold at any sampled step from 96 onward.

Later, the weight derivative has a larger effect on the direction of the update. The table gives median relative L2 differences from full MXFP8 backward on the same NVFP4 state, pooled across all blocks. Each column covers 33 paired Muon observations at steps 384–1,500. The update uses the actual FP32 masters.

| Single derivative switched to MXFP8 | Raw V | V update | Raw O | O update |
|---|---:|---:|---:|---:|
| None | 17.25% | 34.05% | 17.45% | 32.84% |
| O input | 13.93% | 32.19% | 17.07% | 32.84% |
| O weights | 17.25% | 34.07% | 14.52% | 13.94% |
| QKV input | 16.92% | 33.87% | 16.45% | 32.60% |
| QKV weights | 15.88% | 17.53% | 17.45% | 32.84% |

The late NVFP4 raw norm ratios were 0.979 for V and 0.990 for O. Their master update norm ratios were 0.999 and 1.006. The [solver replay](../periods/README.md) found that 99.96% of total squared Muon update disagreement came from direction. The last three Newton–Schulz iterations amplified differences concentrated in directions that initially carried little energy. The same comparison under AdamW gave much smaller V and O update differences of 6.47% and 6.73%.

[Whole-model norms](norms.csv) also stayed similar between precisions as the weights evolved independently. In the final 250 updates the median pre-clip gradient norms across seed medians were 3.16 for NVFP4 and 3.23 for MXFP8 with Muon. AdamW gave 0.93 and 0.94. Muon exceeded the clip threshold on 99.69% and 99.53% of all updates respectively. Clipping acts on both recipes.

## Training at fixed data

Each model saw 12.288 million positions over 1,500 updates with identical masks. Means use seeds 741–743 and 157,696 separate held-out targets. Values below compare loss in nats per masked byte against standard NVFP4. Negative changes are better. QK RMSNorm and the BF16 attention core stay fixed.

| MXFP8 scope | AdamW loss Δ | Seeds improved | Muon loss Δ | Seeds improved |
|---|---:|---:|---:|---:|
| O dX only | −0.00457 | 2/3 | −0.00245 | 3/3 |
| O dW only | +0.00575 | 1/3 | −0.00271 | 3/3 |
| O dX and dW | −0.00383 | 2/3 | −0.00409 | 2/3 |
| QKV dX only | +0.00177 | 1/3 | +0.00281 | 0/3 |
| QKV dW only | +0.00719 | 0/3 | −0.00058 | 2/3 |
| QKV dX and dW | +0.00014 | 1/3 | −0.00180 | 2/3 |
| Both projections, both derivatives | −0.00678 | 2/3 | −0.00587 | 3/3 |
| All backward | −0.01055 | 3/3 | −0.00947 | 3/3 |
| Full forward and backward | −0.01109 | 3/3 | −0.01244 | 3/3 |

**The O projection was the stronger individual target.** Changing both derivatives at O improved mean loss for each optimizer on both held-out windows. Changing just QKV produced smaller gains on the primary window for Muon, and a small regression for AdamW. The joint QKV and O intervention recovered 61% of the AdamW gap and 47% of the Muon gap to all-MXFP8 training. It retained an improvement of 0.00700 and 0.00573 respectively when scoring all learned weights through the same MXFP8 graph.

**The derivative effects interact.** Switching QKV dX alone hurt all three Muon seeds. QKV dW alone hurt all three AdamW seeds. In combination they did better than the sum of the two individual changes on each optimizer on average. For Muon, switching O dX or O dW separately helped all seeds on the primary window, yet increased mean loss by 0.00313 and 0.00178 on the smaller window averaged over the last two checks. Three paired seeds cannot establish a reliable ranking of these small changes. The QKV intervention includes Q and K, so it cannot identify the effect of changing V dW alone.

## Improving NVFP4 packing without changing the products

The two-choice dY packer tries both 6 and 4 as the maximum magnitude in the initial quantized block. It selects the better direction by squared cosine before applying the existing MS-EDEN correction and stochastic scale rounding. Only the arriving gradients at QKV and O change, in both packing orientations. The X and W experiment instead fits the E4M3 scale for each of two fixed candidate payloads to minimize block reconstruction error.

| NVFP4 backward pack | AdamW loss | Accuracy | Muon loss | Accuracy |
|---|---:|---:|---:|---:|
| Current | 0.47795 | 85.55% | 0.44403 | 86.48% |
| Refit X and W columns | 0.48087 | 85.44% | 0.44367 | 86.55% |
| Two choices for dY | 0.47238 | 85.75% | 0.44249 | 86.60% |
| Both changes | 0.47609 | 85.59% | 0.44326 | 86.57% |
| Full MXFP8 control | 0.46687 | 85.85% | 0.43158 | 86.90% |

**Two-choice dY improved all six pairs** on the large window with either native or common MXFP8 validation. It recovered 50.2% of the AdamW gap and 12.3% of the Muon gap. AdamW loss changes were −0.00395, −0.01210 and −0.00066. Muon changes were −0.00172, −0.00061 and −0.00227. The original smaller window averaged over two late checkpoints gave −0.00105 for AdamW and +0.00065 for Muon. The column-only change regressed all six smaller-window comparisons. Combining the changes lowered the mean gain from dY alone for both optimizers.

### What did two-choice dY change on the same states?

| Measurement | AdamW standard → two-choice | Muon standard → two-choice |
|---|---:|---:|
| Early relative V spikes out of 1,440 | 237 → 190 | 273 → 153 |
| Early raw V discrepancy | 21.13% → 19.86% | 22.40% → 20.30% |
| Late raw O discrepancy | 15.33% → 15.16% | 17.45% → 17.26% |
| Late O update discrepancy | 6.73% → 6.65% | 32.84% → 32.79% |
| Late V update discrepancy | 6.47% → 6.47% | 34.05% → 33.87% |
| Late update discrepancy over all hidden matrices | 11.48% → 11.46% | 36.71% → 36.78% |

The dY change brought O updates closer to the MXFP8 reference on all 33 late comparisons per optimizer. It brought the combined hidden update closer in 33/33 AdamW and 18/33 Muon comparisons. The gain in validation coexisted with little overall change in the Muon discrepancy. The experiment cannot attribute that gain specifically to fewer early V spikes. The earlier [64-step O intervention](../periods/README.md) removed every measured early spike with a smaller benefit than full backward protection.

## Cost in complete updates

All five repeated controls matched every training record, five checkpoint scores and final readouts on all seeds. These times use single-pass CUDA graphs on RTX 5090s, with AdamW on GPU 0 and Muon plus AdamW on GPU 1. Compare speeds within each optimizer. Group medians and paired speed ratios use different aggregation, so ratios can differ slightly from dividing displayed times.

| Policy | AdamW ms | Speed vs MXFP8 | Muon ms | Speed vs MXFP8 |
|---|---:|---:|---:|---:|
| Full MXFP8 | 10.082 | 1.000× | 11.763 | 1.000× |
| Standard NVFP4 | 8.733 | 1.155× | 10.451 | 1.127× |
| MXFP8 QKV backward | 8.962 | 1.126× | 10.668 | 1.104× |
| MXFP8 O backward | 8.973 | 1.124× | 10.687 | 1.104× |
| MXFP8 QKV and O backward | 9.190 | 1.098× | 10.868 | 1.080× |
| NVFP4 X and W refit | 8.774 | 1.154× | 10.432 | 1.126× |
| NVFP4 two-choice dY | 8.722 | 1.155× | 10.460 | 1.126× |
| NVFP4 both changes | 8.776 | 1.152× | 10.446 | 1.129× |

Two-choice dY ran at 1.0008× and 1.0002× standard NVFP4 throughput. It won 7/12 and 6/12 paired groups. Treat full-step speed as unchanged. Sampled backward alone was 0.55% and 0.37% slower. Incremental setup peaks were 1,742 and 1,498 MiB for dY versus 1,738 and 1,502 MiB for standard NVFP4. These are setup allocations in a process with several captured graphs.

The [four-encoder comparison](../../projection_dy/README.md) found that the mean Muon improvement transferred, while E128 AdamW regressed. The short E32 trials still show higher fixed-token loss than MXFP8. They also miss the 1.30× full-update target. Production defaults are unchanged.

[Summary and spread](summary.csv) · [Interactions](interactions.csv) · [Paired timing groups](groups.csv) · [Setup memory](memory.csv)
