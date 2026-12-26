# How Muon amplifies NVFP4 backward differences

[Iteration measurements](iterations.csv) · [Singular directions](spectrum.csv) · [Edited inputs](edits.csv) · [Protocol and reproduction](protocol.md) · [V spike diagnosis](../output/README.md) · [Effects on validation loss](../roles/README.md)

**The largest sustained change occurred in the direction of the SiTU updates.** Muon increased the disagreement between NVFP4 and MXFP8 backward even when we used FP32 arithmetic for the solver. Both runs gave almost the same update magnitude. Early V spikes have a separate origin in the gradient entering O.

The three-seed D512 comparison holds the entire pre-update state, NVFP4 forward and masked batch fixed for each replay. The 18.2M bidirectional encoder uses RMS prenorm, QK RMSNorm, FP32 RoPE and BF16 attention. The four linears change backward precision. Percentages below measure the L2 norm of the difference divided by the MXFP8 backward norm. Late values are medians across 33 observations from steps 384–1,500. The [original trace](../trace/README.md) uses a median of step medians for its first table, which gives slightly different estimates.

## Where amplification occurs

| Muon stage | All matrices | All with FP32 solve | V | O | SiTU |
|---|---:|---:|---:|---:|---:|
| After normalization | 12.11% | 12.10% | 12.98% | 11.76% | 17.74% |
| Iteration 1 | 12.77% | 12.77% | 13.15% | 11.79% | 17.86% |
| Iteration 2 | 15.63% | 15.62% | 15.27% | 13.04% | 19.55% |
| Iteration 3 | 21.19% | 21.16% | 20.54% | 16.86% | 24.34% |
| Iteration 4 | 29.19% | 29.12% | 29.02% | 23.75% | 32.30% |
| Iteration 5 | **35.86%** | **35.71%** | **33.95%** | **32.80%** | **39.64%** |

The normal solver uses BF16. The FP32 column uses the same BF16 inputs and changes arithmetic from normalization onward. On the first update the final discrepancy was larger, 71.25% versus 69.11%. The BF16 replay reproduced every sampled solver output exactly. Reducing iteration count would also change the optimization algorithm. These measurements provide no training-quality comparison of different iteration counts.

Across the seven projection families, the [late gradient trace](../../../rounding_width/widths.csv) shows 20.84% raw discrepancy, 7.55% after updating momentum and 13.03% at the Nesterov input. The FP32 master change after shape scaling and decay differed by 37.43% for Muon versus 9.06% for AdamW on its own states. The corresponding Muon norm ratio was 1.0013. The first two blocks together accounted for about 59% of squared master disagreement.

## Why small directions matter

For each logical SiTU matrix, order the 512 singular directions of the reference Nesterov input by decreasing singular value. The leading 128 directions carry 92.4% of the squared input norm and 66.8% of the squared input discrepancy. After the solver they contain 24.1% of the squared output norm and just 7.9% of the squared discrepancy.

For a normalized singular value s, one ideal arithmetic step applies the polynomial 3.4445 s − 4.775 s³ + 2.0315 s⁵. Its slope near zero is 3.4445. This makes small singular components more influential. To test whether the observed differences in these components matter, we changed the solver input directly and reran the same BF16 solve.

| Directions kept from the NVFP4 minus MXFP8 difference | Solver discrepancy remaining, MXFP8 basis | NVFP4 basis |
|---|---:|---:|
| Leading 32 only | 13.4% | 17.3% |
| Remaining 480 only | 99.7% | 99.5% |
| Leading 128 only | 28.2% | 34.7% |
| Remaining 384 only | **96.9%** | **96.4%** |
| Leading 256 only | 49.8% | 55.9% |
| Remaining 256 only | 89.2% | 86.4% |

The table measures discrepancy norms. The rows are independent interventions and their values do not add. Both choices of basis give the same conclusion. For SiTU, changing only local dW at fixed NVFP4 dX reproduced 95.8% of the full squared solver discrepancy in the median. Changing only dX at fixed MXFP8 dW gave 6.3%. These two comparisons share a cross term. For AdamW the leading 128 first-moment directions retained 68.3% of squared SiTU update discrepancy.

## What this means for training

SiTU accounts for 74.9% of squared Muon master disagreement here and [76.9% at D1024](../../../rounding_width/README.md). Matrix sizes and learning-rate multipliers affect those shares. The separate [training study](../roles/README.md) found that changing only SiTU dW to MXFP8 lowered mean loss by 0.00427 nats per masked byte, compared with 0.00132 for V and 0.00176 for O. Each improved two of three seeds. These are independent changes and cannot be summed. Across all linears, [changing dX alone](../README.md) helped every seed of both optimizers.

For a kernel intervention, prioritize SiTU dW in the first blocks and track the downstream solver change alongside raw gradient error. Keep the early O dY issue separate. [Eliminating every measured early Muon spike](../output/README.md) with a sequence-mean correction for 64 steps still worsened loss on all three seeds. This replay cannot assign a fraction of loss to a singular direction or establish that weakening orthogonalization helps. No training defaults changed.
