# Does a more accurate SiTU weight gradient help training?

**Yes, across all four seeds in this study.** Restoring the BF16 local SiTU weight gradient closed 29.5% of the mean native validation loss gap to MXFP8, and 41.1% of the gap at a common BF16 readout. The remaining native loss penalty was 0.00521. This diagnostic duplicates work and has no measured speed advantage.

[Interactive learning curves](../step_loss/index.html) · [Protocol](protocol.md) · [Means](summary.csv) · [Individual seeds](seeds.csv) · [Paired differences](means.csv) · [Endpoint limits](bounds.csv) · [One-step observations](../step_loss/README.md)

## Matched training

The 16-block D512 decoder trained for 3,000 updates and 12.288M targets per seed. QKV uses five-step per-head Muon. Each branch uses RMS prenorm. Attention uses QK norm, FP32 RoPE and BF16 causal SDPA. Only the local SiTU weight gradients change between the two NVFP4 arms. The extra calculation recomputes the gate and up preactivations in BF16 at the same inputs. NVFP4 still supplies the model's forward value and the gradient to the previous layer. All NVFP4 draws remain aligned.

| Hidden linear recipe | Late loss | Accuracy | Common BF16 loss | Clipped steps |
|---|---:|---:|---:|---:|
| MXFP8 | 0.766266 | 76.277% | 0.766109 | 43.01% |
| NVFP4 | 0.773651 | 76.108% | 0.771124 | 44.24% |
| NVFP4 with BF16 SiTU dW | 0.771476 | 76.147% | 0.769064 | 43.12% |

Late loss averages the five evaluations from steps 2,600 to 3,000. The change versus NVFP4 was −0.002175 with a paired 95% interval of [−0.003980, −0.000371]. At a common BF16 readout it was −0.002060 [−0.003683, −0.000436]. Both readouts improved on every seed. The accuracy gain of 0.038 percentage points was uncertain [−0.073, +0.149]. Neither frozen endpoint criterion against MXFP8 passed.

| Window ending at | Native loss change | Seeds improved |
|---:|---:|---:|
| 500 | −0.00413 | 3/4 |
| 1,000 | −0.00321 | 4/4 |
| 1,500 | −0.00074 | 2/4 |
| 2,000 | −0.00018 | 1/4 |
| 2,500 | −0.00372 | 4/4 |
| 3,000 | −0.00218 | 4/4 |

The advantage fluctuated during learning. The [replay screen](../step_loss/README.md) detected an early effect despite a negligible mean effect at the final probed checkpoint. The full runs test sustained exposure, and improvements can accumulate from earlier steps. Reusing the same four seeds limits generalization. The controls do not isolate which of the saved operands, derivative calculations or weight-gradient products mattered most.

[Separating gate/up from down](../step_loss/parts/README.md) found a stronger early signal for down dW. Both contributed at the middle checkpoint. Recomputing all SiTU weight gradients using MXFP8 captured much of the local effect. That result has no long-run qualification.

[Reusing the saved gate and up values](../step_loss/saved/README.md) retained only 28% of the early down dW improvement in the mean. Their BF16 storage preserves the quantization error from the gate/up projection. [Expanding the gate/up scale search and applying a gain](../step_loss/gate/README.md) reduced local error, with little evidence of improved late loss.
