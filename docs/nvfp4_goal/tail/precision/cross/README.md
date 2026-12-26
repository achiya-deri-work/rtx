# Which part of the decoder accounts for the loss gap?

The component shares below include changes to the stochastic rounding stream. In the [follow-up](../directions/README.md), aligning the draws with NVFP4 SiTU reduced the additional projection gap from 0.00421 to 0.00228. Treat these shares as descriptive of the original schedules.

[Interactive curves](../index.html) · [Matched protocol](../protocol.md) · [Scores](summary.csv) · [Seeds](seeds.csv) · [Effects by seed](effects.csv) · [Mean effects](means.csv)

**Keep QKV and O in MXFP8 first if the model needs a precision compromise.** In this four-seed test of a 16-block Muon decoder, changing only SiTU to NVFP4 had a smaller average late loss cost than changing only QKV and O. The difference varied by seed. Neither mixed recipe cleared the frozen endpoint criteria for equivalence to MXFP8.

We trained all four combinations for 3,000 updates on the same 12.288M targets per run. The precision changes cover forward and backward. All runs keep RMS prenorm before attention and SiTU, QK norm, FP32 RoPE, BF16 attention and BF16 residuals. Each late score averages five evaluations on the same 65,536 disjoint targets at steps 2,600 through 3,000.

| NVFP4 components | Late loss | Late accuracy | Common BF16 late loss | Final loss | Final accuracy | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.77120 | 76.146% | 0.77092 | 0.80576 | 75.203% | 2,906 |
| SiTU | 0.77405 | 76.078% | 0.77223 | 0.80633 | 75.202% | 2,827 |
| QKV and O | 0.77606 | 75.984% | 0.77447 | 0.81101 | 75.052% | 2,902 |
| Both | 0.77825 | 75.982% | 0.77482 | 0.81122 | 75.143% | 2,773 |

## How robust is the difference?

Values below are changes in late native loss from full MXFP8. A positive value means higher loss. The interaction is the joint change minus the two isolated changes.

| Seed | QKV and O | SiTU | Both | Interaction |
|---:|---:|---:|---:|---:|
| 713 | +0.00540 | +0.00187 | +0.00398 | −0.00330 |
| 714 | +0.00875 | +0.00372 | +0.01123 | −0.00124 |
| 715 | +0.00879 | +0.00374 | +0.01018 | −0.00235 |
| 716 | −0.00348 | +0.00207 | +0.00285 | +0.00426 |
| Mean | +0.00487 | +0.00285 | +0.00706 | −0.00066 |

Averaging the two possible orders of changing precision assigns 0.00454 of the joint loss gap to the projections and 0.00252 to SiTU. The interaction is small compared with its seed standard deviation of 0.00338. The 64% projection share describes this sample. The fourth seed reversed the ordering, and the design changes QKV and O together. It cannot isolate V or O, or separate forward from backward effects.

During the first five evaluations the loss costs were 0.03289 for QKV and O and 0.01693 for SiTU. By the window ending at 2,000 updates they had narrowed to 0.00278 and 0.00368 respectively. The ranking can change over training.

Reevaluating all trained weights with common BF16 arithmetic leaves a gap of 0.00355 for QKV and O and 0.00132 for SiTU. The precision used at evaluation therefore explains only part of the observed gap. Stochastic rounding streams depend on the chosen implementation.

## Complete updates on two RTX 5090s

[Interleaved timing](../timings.csv) · [Phase medians](../phases.csv) · [Equal-time estimates](../equal_time.csv)

| NVFP4 components | GPU 0 p50 / p95 / p99 ms | GPU 0 gain | GPU 1 p50 / p95 / p99 ms | GPU 1 gain |
|---|---:|---:|---:|---:|
| SiTU | 27.45 / 27.50 / 27.50 | 3.13% | 26.55 / 26.62 / 26.62 | 3.13% |
| QKV and O | 27.88 / 27.93 / 27.93 | 1.62% | 26.91 / 26.93 / 26.93 | 1.70% |
| Both | 26.99 / 27.05 / 27.06 | 4.97% | 26.05 / 26.07 / 26.08 | 5.13% |

Each candidate had its own MXFP8 reference on each board. Reference median times were 28.32 ms on GPU 0 and 27.36–27.39 ms on GPU 1. Gains invert the median of the four candidate-to-reference latency ratios. Every group favored its NVFP4 candidate. The projection-only improvement remained below the 2% screening threshold. Each percentile uses 16 averages of six consecutive CUDA Graph updates, including both optimizers. The MXFP8 reference states matched across the three pairings at steps 500 and 518. These are steady replay gains on the full decoder.

Changing SiTU saved 0.47–0.49 ms in model forward and 0.38–0.43 ms in backward. QKV and O saved about 0.11 ms and 0.36 ms respectively. SiTU alone saved 79 MiB of peak allocation against 5 MiB for QKV and O. Across the four training workers per recipe, mean measured duration including validation and setup was 93.66 s for MXFP8, 92.28 s for NVFP4 SiTU, 93.13 s for NVFP4 projections and 91.66 s for both. These durations were measured separately from the paired replay.

When converting replay rate into additional updates, SiTU alone beat MXFP8 on 23 of 44 overlapping late stopping points, QKV and O on 16, and both on 22. The corresponding average loss changes were −0.00102, +0.00173 and −0.00078. These are interpolated estimates with different token counts and correlated windows. No policy reliably wins at equal time. Full MXFP8 remains the reference for quality.
