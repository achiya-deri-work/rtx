# Should we keep QKV or O in MXFP8?

Changing which projections consume random draws can affect SiTU rounding. The [follow-up](../directions/README.md) measured that sensitivity for joint QKV and O changes. The individual QKV and O rankings here still include that source of variation.

[Interactive comparison](index.html) · [Protocol and reproduction](protocol.md) · [Seed scores](seeds.csv) · [Summary](summary.csv) · [Seed effects](effects.csv) · [Mean effects](means.csv)

**For this 16-block Muon decoder, the best measured mean late loss among NVFP4 SiTU models came from keeping both projections in MXFP8.** If changing one more projection group, O had the lower mean loss at the end and the larger penalty early in training. The late ranking is uncertain.

## Matched training

Each row uses four seeds and 12.288M ordered training targets per seed. Both forward and backward use the indicated precision. All models keep BF16 attention, QK RMSNorm, FP32 RoPE, RMS prenorm on both branches, BF16 residuals and the same Muon and AdamW settings. Each late score averages five evaluations at updates 2,600–3,000 on the same 65,536 held-out byte targets. The common column evaluates all hidden linears and SiTU in BF16 on each model's own trained weights.

| NVFP4 components | Late loss | Late accuracy | Common BF16 late loss | Final loss | Final accuracy | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.77120 | 76.146% | 0.77092 | 0.80576 | 75.203% | 2,906 |
| SiTU | 0.77405 | 76.078% | 0.77223 | 0.80633 | 75.202% | 2,827 |
| SiTU and O | 0.77600 | 76.040% | 0.77412 | 0.80915 | 75.173% | 2,795 |
| SiTU and QKV | 0.77702 | 76.002% | 0.77476 | 0.81041 | 75.127% | 2,794 |
| SiTU, QKV and O | 0.77825 | 75.982% | 0.77482 | 0.81122 | 75.143% | 2,773 |

Neither split model cleared the two [frozen endpoint criteria](../margins.json) against full MXFP8. These are short, exploratory runs. In particular, the last evaluation was harder than the preceding four for all recipes.

### Loss change from NVFP4 SiTU alone

Here “Add O” means NVFP4 for SiTU and O, with QKV in MXFP8. “Add QKV” means NVFP4 for SiTU and QKV, with O in MXFP8. Both passes change throughout the decoder. Positive numbers mean higher loss. The interaction is the joint change less the sum of both isolated changes. The two split recipes had identical final CUDA random states for each seed. The other corners use different random draws.

| Seed | Add QKV | Add O | Add both | Interaction |
|---:|---:|---:|---:|---:|
| 713 | +0.00188 | +0.00159 | +0.00211 | −0.00136 |
| 714 | +0.00794 | +0.00806 | +0.00751 | −0.00849 |
| 715 | +0.00312 | −0.00045 | +0.00644 | +0.00377 |
| 716 | −0.00105 | −0.00137 | +0.00078 | +0.00319 |
| Mean | +0.00297 | +0.00196 | +0.00421 | −0.00072 |

Three seeds had less than 0.00033 difference between the two split recipes. Seed 715 accounted for most of the mean advantage of changing O. The paired standard deviations for the two isolated changes were 0.00374 and 0.00425. With four seeds, the interaction is also too uncertain to identify a reliable benefit from changing both.

| Window ending at update | Add QKV | Add O | Add both |
|---:|---:|---:|---:|
| 500 | +0.01090 | +0.02133 | +0.03231 |
| 1,000 | +0.00436 | +0.00449 | +0.00964 |
| 1,500 | +0.00334 | +0.00457 | +0.00868 |
| 2,000 | −0.00056 | +0.00014 | +0.00378 |
| 2,500 | +0.00169 | +0.00069 | +0.00338 |
| 3,000 | +0.00297 | +0.00196 | +0.00421 |

The first 500 updates substantially overstate the final loss difference, especially for O. The average late changes at common BF16 precision were +0.00252 for QKV and +0.00189 for O. Evaluation precision alone cannot explain those differences.

## Complete update speed

[Timing groups and percentiles](timings.csv) · [Phase measurements](phases.csv) · [Equal-time projections](equal_time.csv) · [Loss thresholds](thresholds.csv)

| NVFP4 components | GPU 0 p50 / p95 / p99 ms | GPU 0 gain | GPU 1 p50 / p95 / p99 ms | GPU 1 gain |
|---|---:|---:|---:|---:|
| SiTU | 27.45 / 27.50 / 27.50 | 3.13% | 26.55 / 26.62 / 26.62 | 3.13% |
| SiTU and O | 27.24 / 27.27 / 27.27 | 4.17% | 26.29 / 26.32 / 26.32 | 4.14% |
| SiTU and QKV | 27.22 / 27.28 / 27.28 | 4.08% | 26.30 / 26.32 / 26.34 | 4.11% |
| SiTU, QKV and O | 26.99 / 27.05 / 27.06 | 4.97% | 26.05 / 26.07 / 26.08 | 5.13% |

Full MXFP8 reference medians ranged from 28.32 to 28.36 ms on GPU 0 and 27.37 to 27.39 ms on GPU 1. Each candidate was paired directly with full MXFP8. Speedup is the reciprocal of the median candidate-to-control latency ratio across four interleaved groups. Every split group exceeded the 2% full-update screen. Each percentile describes 16 samples of six complete CUDA Graph updates including Muon and AdamW. Replayed reference states matched at steps 500 and 518 across the four comparisons on each board. This screen is separate from the individual projection kernel thresholds.

| Savings vs full MXFP8 | GPU 0 forward | GPU 0 backward | GPU 1 forward | GPU 1 backward |
|---|---:|---:|---:|---:|
| SiTU and O | 0.492 ms | 0.681 ms | 0.470 ms | 0.604 ms |
| SiTU and QKV | 0.589 ms | 0.548 ms | 0.570 ms | 0.518 ms |

The two split recipes have similar total speed. Each buys roughly one more percentage point of throughput beyond SiTU alone and saves another 32–34 MiB. Across the four training workers per recipe, including setup and validation, mean times were 93.66 s for full MXFP8, 92.28 s for NVFP4 SiTU, 90.40 s for SiTU and O, 90.51 s for SiTU and QKV, and 91.66 s for full NVFP4. The worker measurements were separate and include varying compile costs.

Both split recipes beat full MXFP8 at 25 of 44 overlapping equal-time comparisons. Mean estimated changes were −0.00195 for SiTU and O and −0.00134 for SiTU and QKV. At the specific time each split schedule finished 3,000 steps, the sign reversed and both trailed by more than 0.017. This sensitivity to the stopping point prevents claiming better quality at equal time.

## What changes on exactly the same weights?

[Eight readouts per checkpoint](readout_scores.csv) · [Effects by seed](readout_effects.csv) · [Mean effects](readout_means.csv) · [Layer groups](local.csv) · [Layer group means](local_means.csv)

For each of three training recipes on seeds 713 and 714 we replayed the timed trajectory to update 3,000. All six reproduced the archived native held-out scores for the last five evaluations, the final weight digest and the final CUDA RNG digest. With the weights and SiTU fixed, we changed only QK, V and O forward precision in all 16 blocks. Each of the first three columns below switches one projection group from MXFP8 to NVFP4, keeping the other two in MXFP8. The last switches all three. Entries are mean increases in late held-out loss.

| NVFP4 during training | QK only | V only | O only | QK, V and O |
|---|---:|---:|---:|---:|
| None | +0.00069 | +0.00080 | +0.00064 | +0.00214 |
| SiTU and QKV | +0.00057 | +0.00039 | +0.00084 | +0.00154 |
| SiTU and O | +0.00031 | +0.00057 | +0.00022 | +0.00174 |

Changing V had a smaller effect on the models trained with NVFP4 QKV. Changing O had a smaller effect on the models trained with NVFP4 O. The ordering also holds when averaging over the four precision settings of the other two groups. This pattern is consistent with adaptation. The two-seed comparison cannot establish its cause. Changing evaluation arithmetic on one model is distinct from changing a training path, which also changes backward products and subsequent weight updates.

### Local projection errors at step 3,000

The table averages six trained models. Each comparison uses identical inputs and weights against a BF16 linear. The final two columns pool NVFP4 error over the specified layers. Q and K after RMSNorm use their trained affine parameters and are measured before RoPE.

| Signal | MXFP8 relative RMS | NVFP4 relative RMS | NVFP4 blocks 1–4 | NVFP4 blocks 13–16 |
|---|---:|---:|---:|---:|
| Q | 3.04% | 9.90% | 8.81% | 10.90% |
| Q after norm | 3.19% | 10.38% | 9.20% | 11.19% |
| K | 2.92% | 9.50% | 7.77% | 10.84% |
| K after norm | 3.16% | 10.28% | 8.43% | 11.15% |
| V | 3.63% | 11.84% | 12.49% | 11.56% |
| O | 2.93% | 9.50% | 9.27% | 8.97% |

V has the largest local error, yet its effect on validation depends on the trained weights. Q and K show the clearest increase with depth. Normalizing them does not remove the angular error. This test leaves QK norm enabled throughout and cannot answer whether removing it would improve training. O uses the identical native attention output for both precision choices, isolating projection error from upstream changes.

The attention core stayed BF16 in every run. The [earlier four-way study](../cross/README.md) attributed about 64% of the joint late loss increase to QKV and O and 36% to SiTU, averaging both orders of changing precision. These percentages are specific to this training recipe. The split results give no consistent reason to protect only V or O.
