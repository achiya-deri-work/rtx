# Where the E36 NVFP4 loss gap comes from

[Interactive curves](index.html) · [Protocol](protocol.md) · [All 36 runs](seeds.csv) · [Paired bounds](summary.csv) · [Gradient breakdown](norms/summary.csv) · [Projection timings](projections.csv) · [Reproduction](reproduce.md)

**With Muon, projections and SiTU each explain about half the loss difference at 600 steps.** Every seed lost ground against MXFP8 when switching either family alone. The mean AdamW differences were small and favored NVFP4, with substantial uncertainty. Training finished with finite metrics in every cell. None of the ten comparisons established noninferiority on both loss and accuracy.

## Matched training

The 18 new runs complete a two-by-three comparison with the [18 original runs](../e36/README.md). Each cell uses seeds 711–713. The same seed has identical initial weights, tokens, optimizer policy and training horizon. MoE routing may diverge as weights and activations change. Precision changes include the saved operands, gradient rules and stochastic draws.

Each model has 89.0M parameters, 35.9M active, six D768 blocks, H128 experts, top six of 36, shared H768, RMS prenorm, QK normalization, BF16 causal attention and no sink. Balanced routing pools the local tokens. This is a training comparison with cross-token routing. It does not assess autoregressive decoding. Each run trained on 4,608,000 ordered byte targets and evaluated 122,880 disjoint targets at each checkpoint. Muon covers the logical hidden matrices with AdamW on the remaining parameters.

The table identifies which layers switched from MXFP8 to NVFP4. SiTU includes both shared and routed experts. Fixed sets only the outer multiplier of the routed weights to 2⁻¹⁰. Per-square scaling still selects /4 or /6. Throughput and mean peak allocation cover updates 101–600. These are separate training sessions with the original schedules. Compare within optimizer because Muon used GPU 0 and AdamW used GPU 1.

| Optimizer | NVFP4 layers | Loss | Δ loss | Accuracy | Δ pp | k tokens/s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Muon | None | 0.85625 | — | 73.481% | — | 258.8 | 3.51 |
| Muon | QKV + O | 0.86564 | +0.00939 | 73.176% | −0.305 | 262.6 | 3.39 |
| Muon | SiTU dynamic | 0.86643 | +0.01018 | 73.143% | −0.338 | 274.5 | 3.02 |
| Muon | SiTU fixed | 0.86637 | +0.01012 | 73.175% | −0.306 | 274.9 | 3.02 |
| Muon | Both dynamic | 0.87496 | +0.01871 | 72.896% | −0.585 | 278.0 | 2.88 |
| Muon | Both fixed | 0.87512 | +0.01887 | 72.961% | −0.521 | 278.5 | 2.93 |
| AdamW | None | 0.96092 | — | 70.314% | — | 366.3 | 3.84 |
| AdamW | QKV + O | 0.96020 | −0.00073 | 70.349% | +0.035 | 373.5 | 3.73 |
| AdamW | SiTU dynamic | 0.95978 | −0.00115 | 70.285% | −0.029 | 399.8 | 3.35 |
| AdamW | SiTU fixed | 0.95682 | −0.00410 | 70.471% | +0.157 | 400.4 | 3.35 |
| AdamW | Both dynamic | 0.95969 | −0.00123 | 70.377% | +0.062 | 405.9 | 3.20 |
| AdamW | Both fixed | 0.95917 | −0.00175 | 70.407% | +0.092 | 406.6 | 3.26 |

For Muon with fixed scaling, the paired gap is +0.01887 at step 600 and +0.02277 averaged over steps 400, 500 and 600. Switching both evaluations to BF16 retains +0.01527 at step 600. Averaging the two orders of switching precision gives +0.00907 from projections and +0.00980 from SiTU. The interaction, joint minus both individual differences, is −0.00065 with sample SD 0.00406. The dynamic version gives +0.00896 and +0.00975 with interaction −0.00086. [Effects per seed](effects.csv) and [means](means.csv) include common BF16 evaluation and all [checkpoints](trajectory.csv).

The AdamW projection-only loss changes were −0.00080, +0.00508 and −0.00646. Even the favorable fixed SiTU-only result has a lower one-sided 95% accuracy bound of −0.054 pp versus a −0.033 pp margin. The margins use one sample SD of the three MXFP8 controls for each optimizer and metric. Three seeds at this horizon leave considerable uncertainty. [Longer runs on other architectures](../factorial/README.md) show that the differences can shrink with training.

Across the 18 runs with NVFP4 projections, final native validation covered 10,192,158,720 input elements each for QKV and O. Maximum magnitudes were 7.3125 and 7.875. None exceeded the /4 boundary of 14. This check covers the held-out forward inputs only.

## Where the gradient norm accumulates

Four separate, untimed seed 711 runs measured pre-clip FP32 gradients on all 600 updates. Each step checks that the sum of squared logical norms recovers the global squared norm and that the applied multiplier matches clipping at 1. The probe splits Q/K/V and gate/up and counts the tied embedding and head once. These trajectories are excluded from the training table.

| Updates 501–600 | Median norm | Steps clipped | Median multiplier | O share | Shared down share | All routed share |
|---|---:|---:|---:|---:|---:|---:|
| Muon MXFP8 | 1.212 | 98% | 0.825 | 39.86% | 22.14% | 2.65% |
| Muon both fixed | 1.160 | 96% | 0.862 | 38.29% | 22.53% | 3.30% |
| AdamW MXFP8 | 0.530 | 0% | 1.000 | 11.41% | 8.55% | 6.38% |
| AdamW both fixed | 0.554 | 0% | 1.000 | 12.01% | 7.78% | 6.79% |

Shares average the fraction of pre-clip squared norm per update. For Muon, dropping O from that sum would leave 18 of 100 MXFP8 steps and eight NVFP4 steps above one. Dropping routed experts would leave 98 and 95 steps above one. No individual O subvector crossed one. This arithmetic describes the observed gradients. It cannot predict how changing clipping would affect a new trajectory or identify which matrix is most sensitive to quantization. The [earlier threshold experiment](../clipping/README.md) supports keeping the global limit at one.

## Projection speed on the actual E36 shape

Use 7,680 × 768 inputs with 2,304 QKV or 768 O outputs. Both HOME 5090s chose the same full-training schedules after screening four per precision twice in opposite orders. Select the lowest combined time, then time the same plan in both directions on held-out groups. GPU 1 reverses the order of layers, capture and comparisons. The fullgraph layer measurements include operand packing, dX and dW. They exclude attention, compilation, the optimizer and data loading.

| GPU | Layer | Original F / B vs MX | Selected F / B vs MX | MX median F / B µs | NV median F / B µs | Worst selected group F / B |
|---|---|---|---|---|---|---|
| [0](xproj0.json) | QKV | 1.550 / 1.214 | 1.496 / 1.273 | 60.33 / 148.47 | 40.19 / 116.78 | 1.485 / 1.268 |
| [1](xproj1.json) | QKV | 1.456 / 1.223 | 1.460 / 1.267 | 56.28 / 142.79 | 38.48 / 112.84 | 1.460 / 1.266 |
| [0](xproj0.json) | O | 1.405 / 1.095 | 1.554 / 1.356 | 28.60 / 77.95 | 18.46 / 57.48 | 1.537 / 1.353 |
| [1](xproj1.json) | O | 1.552 / 1.109 | 1.577 / 1.369 | 28.40 / 75.73 | 18.05 / 55.20 | 1.573 / 1.359 |

Each comparison uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Each arm has 16 samples of 12 replays. Speed is the inverse median of group NV/MX time ratios. The [reported p50, p95 and p99](projections.csv) use the 16 samples directly. Tail estimates are descriptive. The two extra shapes are outside the [original 30](../coverage.csv).

Both searches retained MXFP8 plan 1 with vector quad quantization. The original NVFP4 plan 0 uses K128 and joint dY. The selected QKV plan 1 adds join and fused peaks. O plan 3 also switches to K256, 64×128 dW and wide stores. QKV on GPU 0 gave up some forward speed for better joint time. Both selected plans passed 1.35× forward and 1.20× backward in all groups.

On the same synthetic draw per shape, all four NVFP4 plans agreed exactly on output, dX, dW and CUDA RNG state. Against the FP32 matmuls of the BF16 operands, relative L2 errors were about 12.3% forward and 15.7% for gradients, versus 3.8% for MXFP8. These checks distinguish a schedule change from a precision change. The training trajectories above used plan 0 throughout.

**[Follow-up](../e36_split/README.md).** With MXFP8 SiTU, changing QKV alone and O alone gave similar loss gaps. The selected schedules preserved the full update in deterministic training and both cards selected them after the first-hit search update.
