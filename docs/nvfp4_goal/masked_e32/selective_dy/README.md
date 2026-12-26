# Choosing NVFP4 scales separately for dX and dW on E32

[Follow-up on the X operand](../activation_dw/README.md) tests V and O in the first two blocks. On a new validation window the dX policy improved five of the same six pairs.

[Interactive dashboard](index.html) · [Protocol](protocol.md) · [Summary](summary.csv) · [Seeds](seeds.csv) · [Paired comparisons](pairs.csv) · [Timings](groups.csv) · [Checkpoints](checks.csv)

**Trying two scales for Q, K and O on the dX path lowered validation loss in all six pairs. Applying that same rule only to dW raised it in all six.** The dX change recovered 44.5% of the AdamW gap and 23.1% of the Muon gap to MXFP8 on the larger validation set. Complete updates stayed within 0.31% of standard NVFP4 throughput. This is a numerical experiment, with no change to public defaults.

The [earlier intervention](../v_weight/README.md) replaced both dW operands and the GEMM with MXFP8. Here the CuTe packer changes only how it encodes the incoming gradient dY. For dX it groups channels and multiplies by the weights. For dW it groups tokens and multiplies by the forward input. The partner operand and GEMM stay NVFP4.

## Matched training

All 54 runs used the same bidirectional model, 8,192 positions per update, RMS prenorm, QK RMSNorm and per-sequence Sinkhorn with pooled quotas and repair. We kept optimizer settings fixed. The 18 repeat controls matched all 27,000 original training records exactly.

Values are mean changes in nats per hidden byte from standard NVFP4 after 1,500 updates on seeds 741–743. Negative is better. The evaluation covers 157,696 hidden targets. Speed compares the complete update with the corresponding MXFP8 control on the same GPU.

| Variant | AdamW Δ | Wins | Speed | Muon Δ | Wins | Speed |
|---|---:|---:|---:|---:|---:|---:|
| MXFP8 | −0.01109 | 3/3 | 1.000× | −0.01244 | 3/3 | 1.000× |
| Standard NVFP4 | 0 | — | 1.155× | 0 | — | 1.127× |
| QKV and O | −0.00557 | 3/3 | 1.156× | −0.00153 | 3/3 | 1.128× |
| O | −0.00177 | 2/3 | 1.157× | +0.00095 | 1/3 | 1.129× |
| QK | +0.00459 | 0/3 | 1.155× | −0.00316 | 2/3 | 1.128× |
| QK and O | −0.00444 | 2/3 | 1.156× | −0.00018 | 2/3 | 1.128× |
| QK and O, dX only | −0.00493 | 3/3 | 1.159× | −0.00287 | 3/3 | 1.128× |
| QK and O, dW only | +0.00668 | 0/3 | 1.154× | +0.00216 | 0/3 | 1.126× |
| QK and O, three choices | +0.00192 | 1/3 | 1.152× | +0.00093 | 0/3 | 1.124× |

The dX change moved loss from 0.47795 to 0.47302 with AdamW and from 0.44403 to 0.44116 with Muon. Accuracy improved by 0.206 and 0.100 percentage points. With the common MXFP8 evaluator it improved five of six pairs. The smaller window averaged over the last two checkpoints also improved five of six. Muon's smallest primary improvement was just 0.00038. These seeds were used to explore the alternatives. A comparison on independent seeds or a different width would test generalization.

The all-projection policy had the lowest mean AdamW loss. QK alone had the lowest mean Muon loss and regressed all AdamW seeds. Earlier [transfer across four architectures](../../projection_dy/README.md) already showed that changing both directions across all projections can fail on a different expert model.

## Where the local difference enters

For dW = dYᵀ X, we quantized one operand at a time using the same captured state. X is the forward activation entering the projection. For O it is the attention output before projection. For V it is the normalized block input shared with Q and K. All 432 native weight gradients matched training bit for bit. The table shows late median relative L2 differences from the product of recorded BF16 tensors in FP32. The last three columns replay the local Muon solve with fixed previous momentum and clip factor. [Operand results](operands.csv) · [Individual states](operand_states.csv)

| Projection | Raw dW, dY only | Raw dW, X only | Raw dW, kernel | Muon, dY only | Muon, X only | Muon, kernel |
|---|---:|---:|---:|---:|---:|---:|
| Q | 5.59% | 7.84% | 9.61% | 20.05% | 24.75% | 31.55% |
| K | 7.42% | 7.29% | 10.42% | 13.84% | 25.98% | 29.16% |
| V | 5.00% | 4.73% | 6.90% | 14.43% | 28.28% | 31.26% |
| O | 7.03% | 6.85% | 9.79% | 9.02% | 29.35% | 30.60% |

**X alone caused a larger difference after the solve for all four projections at all 12 late states pooled across layers.** The raw V comparison went the other way in every late state. The same reversal appeared for O in 10 of 12 states. The kernel itself differed from an FP32 product of the same decoded operands by just 0.17%, including BF16 writeback. The [earlier solver study](../v_weight/README.md) shows how the last three Newton–Schulz iterations magnify differences in low-energy directions.

The [block breakdown](depth.csv) shows that this effect is strongest near the input. The following values are after the local Muon solve. The kernel columns include both quantized operands. Each cell is a median across three seeds and four late states per seed.

| Block | V dY only | V X only | V kernel | O dY only | O X only | O kernel |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 18.45% | 46.03% | 48.78% | 9.85% | 40.23% | 41.38% |
| 2 | 17.06% | 35.29% | 38.58% | 9.30% | 37.11% | 38.12% |
| 3 | 15.21% | 24.13% | 27.96% | 8.82% | 32.49% | 33.57% |
| 4 | 11.78% | 15.03% | 18.92% | 8.75% | 25.38% | 26.71% |
| 5 | 9.22% | 9.42% | 13.06% | 8.17% | 19.36% | 20.82% |
| 6 | 11.24% | 8.60% | 13.89% | 9.27% | 16.25% | 18.46% |

There are two distinct effects. [Early V norm spikes](../periods/README.md) disappear when we replace O dX, which sends the gradient back into attention. The continuing difference in weight updates is mostly directional. Two-choice QK and O packing reduced late O dX error from 10.54% to 10.13%. It barely changed the local O solve, from 30.60% to 30.51%. Adding a third scale left the latter at 30.51%.

One limitation of the QK selection is that **V still shares the QKV outer factor**. Its four-bit payload remained identical. The decoded V gradient changed in 57 of 72 late Muon dX samples and 39 of 72 dW samples. Pooled differences from the native decoded V were 3.29% and 3.03%. Treat these as changes to QK packing under shared scaling.

For further diagnosis, test the X operand of O dW in the first two blocks with an independent validation set. This is the clearest local discrepancy. How much it contributes to validation loss remains unknown. The [routed dW intervention](../gradients/README.md) showed that even a large improvement in update agreement can hurt learning. Keep the optimizer recipe fixed.
