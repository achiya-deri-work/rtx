# Why V gradients spike in early NVFP4 training

[Protocol](protocol.md) · [Operand interventions](spikes.csv) · [Disagreement by region](disagreement.csv) · [Token errors](bias.csv) · [Mean corrections](mean_spikes.csv) · [Corrected updates](mean_disagreement.csv) · [Training](summary.csv) · [Seeds](training.csv) · [Timings](timing.csv)

**Quantizing the gradient arriving at the attention output projection caused the early V spikes in D512.** Restoring only that operand removed every spike on both optimizers. The quantization errors reinforce one another when summed across tokens early in training. Preserving just one vector per sequence removes nearly every spike, but the change to final loss depends on when the correction runs.

## Which operand matters?

For attention output A = P V and projected output Y = A Wᵀ, backward computes dA = dY W and dV = Pᵀ dA. The [earlier study](../angle/README.md) traced V spikes to dA. Here the forward and every local dW rule stay NVFP4. The two operands of dA can be restored independently from their BF16 sources.

Each optimizer has 1,440 V head observations over three seeds and ten sampled steps through update 64. A spike is a V weight-gradient norm above 1.10 times the same-state MXFP8 backward reference. Counts include new crossings. The last two columns give the fraction of native squared V gradient disagreement remaining on the original flagged head instances.

| O input-gradient calculation | Muon spikes | AdamW spikes | Muon remaining | AdamW remaining |
|---|---:|---:|---:|---:|
| Native NVFP4 | 274 | 217 | 100% | 100% |
| Both packed operands decoded, FP32 GEMM | 271 | 217 | 100.03% | 100.05% |
| Restore W only | 261 | 209 | 95.36% | 96.31% |
| **Restore dY only** | **0** | **0** | **8.80%** | **9.88%** |
| Restore both | 0 | 0 | 5.88% | 6.78% |
| MXFP8 O dX | 0 | 0 | 3.51% | 2.15% |

The decoded control reproduces the spike pattern closely. Changing the product arithmetic alone has very little effect. Restoring dY brought the pooled norm ratio on the flagged heads from 1.155 to 1.005 with Muon and from 1.153 to 1.006 with AdamW. The MXFP8 reference itself uses quantized derivatives, so a lower discrepancy to it cannot establish better agreement with exact gradients.

## Why the error survives token aggregation

A separate replay collected the actual dY and its packed values. The table shows medians over six blocks and three seeds at six sampled updates from 12 through 64 and eleven from 384 through 1,500. The first error pools all token vectors. The second sums the vectors inside each sequence first. Shared energy is the fraction of squared sequence-sum error explained by a single common vector across the 16 sequences.

| Optimizer and window | dY relative error | Error after summing | Shared energy | Pre-E4M3 error energy / final |
|---|---:|---:|---:|---:|
| Muon early | 10.03% | 16.54% | 69.7% | 95.4% |
| Muon late | 9.69% | 9.61% | 6.3% | 84.8% |
| AdamW early | 9.97% | 18.24% | 74.5% | 95.8% |
| AdamW late | 9.70% | 9.97% | 6.2% | 85.0% |

Early error concentrates at masked positions. The squared norm of the sum of their errors alone was about 100% of the squared norm of the whole sequence error. The [measurements](bias.csv) include the unmasked term separately. The two terms need not add to 100% because their vectors can be correlated. The 6.25% reference for equal-energy uncorrelated sequence errors is close to the late values. These summaries describe this masked-byte task. They do not establish the same effect for image encoders or different masking rates.

One reason the common component matters is that each key receives a weighted sum of many query gradients in Pᵀ dA. A constant error across queries survives with a multiplier given by the attention mass on that key. The measured ordinary sequence sum is a proxy for this weighted reduction. The interventions below test how much correcting that component actually changes V.

## Can a small correction help?

The full NVFP4 GEMMs still run. Compute one FP32 vector per sequence and add it to each native O input gradient before returning BF16.

    correction = mean(dY) W − mean(dA_native)
    dA_corrected = BF16(dA_native + correction)

The correction targets the exact sequence mean up to arithmetic and BF16 rounding. It removed all 274 early Muon spikes and 213 of 217 AdamW spikes, with no new crossings. Remaining squared discrepancies on the original spikes were 18.7% and 10.7%. The maximum Muon ratio was 1.0994, close to the threshold. Even correcting just mean dY quantization error with a single vector for the whole batch left only one Muon and four AdamW spikes.

## Do those changes improve learning?

The same three seeds per optimizer ran for 1,500 updates of 8,192 positions on the six-block D512 bidirectional encoder with RMS prenorm, QK RMSNorm, FP32 rotary tables and BF16 attention. Validation uses 157,696 separate masked targets. Loss is in nats per target. Throughput covers complete updates after step 76 on two HOME RTX 5090s with the original training schedules.

| Policy | Muon loss | AdamW loss | Muon speed vs MXFP8 | AdamW speed vs MXFP8 |
|---|---:|---:|---:|---:|
| MXFP8 | 0.43686 | 0.48164 | 1.000× | 1.000× |
| NVFP4 | 0.45065 | 0.48820 | 1.194× | 1.267× |
| Correct first 64 updates | 0.45275 | 0.48578 | 1.194× | 1.266× |
| Correct all updates | 0.44859 | 0.48513 | 1.177× | 1.240× |

The early arm runs plain NVFP4 in the timed window. The full correction improved two of three seeds per optimizer. Mean accuracy rose from 86.279% to 86.372% for Muon and from 85.224% to 85.330% for AdamW. The common MXFP8 evaluator also favored the full correction on average. Setup peaks for the full correction and control differed by less than 2 MiB. Throughput fell 1.50% for Muon and 2.17% for AdamW. These comparisons use the same original schedules and exclude newer unrelated speed optimizations.

The early-only correction regressed all three Muon seeds, unlike [MXFP8 O dX for 64 steps](../angle/README.md). The full and early correction arms have identical histories at step 64. Suppressing the measured early spikes is insufficient to predict eventual loss. Keep the default unchanged.

**The larger persistent issue remains in SiTU and the Muon solver.** Restoring both O operands lowered the median late V gradient discrepancy from 18.85% to 15.79%. Across all hidden matrices, the Muon update discrepancy only moved from 37.43% to 37.20%. Further work on this O path should require a cheap implementation and stronger learning evidence.
