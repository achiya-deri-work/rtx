# SiTU backward precision in two bidirectional encoders

[Interactive gradient and training results](index.html) · [Protocol and reproduction](protocol.md) · [Per-seed results](seeds.csv) · [Training curves](curves.csv)

## Where the gradients diverge

On matched states the first two blocks account for a growing share of the difference between NVFP4 and MXFP8 backward during Muon training. In the later part of training, the first two blocks’ SiTU weights alone account for **42.7% at D512 and 34.3% at D1024** of the squared difference in FP32 hidden-weight updates. The second model has eight blocks and the first has six.

| Muon diagnostic | D512 | D1024 |
|---|---:|---:|
| First two blocks’ share of update disagreement through step 64 | 32.5% | 25.6% |
| First two blocks’ share from step 384 onward | 58.7% | 47.0% |
| First block’s late relative update difference | 53.8% | 50.7% |
| First block’s late update norm ratio | 1.009× | 1.013× |
| Last block’s late relative update difference | 26.9% | 24.4% |
| O share of late squared disagreement, raw → update | 49.6% → 5.7% | 39.5% → 4.1% |
| V share, raw → update | 8.1% → 7.2% | 3.5% → 7.0% |
| SiTU share, raw → update | 37.9% → 74.9% | 53.9% → 76.9% |

The [block breakdown](blocks.csv) recomputes the contribution from each projection on both widths using the original [matched-state traces](../rounding_width/README.md). The first block has a large change of direction with a small change in magnitude. [Muon’s five iterations](../directions/gradients/spectrum/README.md) make the smaller singular directions more influential. AdamW on its own states shrinks the overall relative disagreement to 9.1% and 8.5%, respectively.

[Early V spikes](../directions/gradients/output/README.md) are a separate effect. Restoring the incoming gradient at O removed all measured spikes at D512. The early-only mean correction worsened final Muon loss on all three seeds. Where an error appears also differs from where higher precision helps. [Interventions by depth](../directions/gradients/depth/README.md) found that SiTU changes near the output improved upstream V and O gradients more than the same changes in the first blocks.

## Testing two changes to SiTU backward

Hold the NVFP4 forward, QKV and O rules, BF16 attention, RMS prenorm, QK RMSNorm, FP32 RoPE and training recipe fixed. Change the number of tokens mixed before quantizing both SiTU weight-gradient operands and the rounding of SiTU gradient scales in both backward orientations. Span 1 keeps paired random signs. Every scale still covers 16 values. The MXFP8 reference switches both directions of all four linear projections. All experiments use 8,192 positions per update and 1,500 updates. Validation covers 157,696 masked bytes per seed. Loss is in nats per masked byte.

The table picks the lowest three-seed mean native loss among the NVFP4 settings for each width and optimizer. This selection is exploratory. Standard NVFP4 uses span 16 with stochastic rounding. The last column counts seeds improved over standard NVFP4.

| Width | Optimizer | MXFP8 loss | Standard loss | Selected setting | Selected loss | Accuracy | Gap recovered | Seeds |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 512 | AdamW | 0.48164 | 0.48820 | Nearest, signs only | 0.48328 | 85.45% | 75% | 3/3 |
| 1024 | AdamW | 0.44097 | 0.44810 | Nearest, span 4 | 0.44456 | 86.56% | 50% | 3/3 |
| 512 | Muon + AdamW | 0.43686 | 0.45065 | Nearest, span 2 | 0.44815 | 86.35% | 18% | 3/3 |
| 1024 | Muon + AdamW | 0.38014 | 0.38937 | Stochastic, span 4 | 0.38780 | 88.15% | 17% | 2/3 |

**There is no universal benefit to combining these changes.** D512 AdamW gained 0.00423 from removing mixing alone, 0.00305 from nearest scales alone and 0.00492 from both together. The gains overlap. With D1024 Muon, changing to nearest at span 16 helped by 0.00137, while doing so at span 4 increased loss by 0.00165. The best Muon result at this width beat nearest span 16 by only 0.00020. Different seeds changed the ordering. [All interactions](interaction.csv) · [All settings](summary.csv)

The common MXFP8 evaluation yielded losses of 0.48022 and 0.44366 for the two AdamW selections, and 0.44310 and 0.38476 for Muon at D512 and D1024 respectively. Both Muon selections still trail MXFP8 training on the common evaluator. The wider experiment reused the same three seeds and data. It did not test span 2. These results do not qualify a default change.

## Global stability

Muon’s pre-clip norms had higher peaks on NVFP4, particularly on seed 741. In the order MXFP8, standard NVFP4 and the selected NVFP4 variant, the D512 peaks were 16.11, 17.98 and 20.52, all at step 170. At D1024 they were 17.03, 20.96 and 20.83, at step 86 for MXFP8 and 93 for both NVFP4 variants. These peaks occur after the period of early V spikes. The last 300 updates had pooled medians of 3.48, 3.44 and 3.44 at D512 and 1.65, 1.71 and 1.71 at D1024. The traces show no sustained norm growth.

Muon clipped over 99.6% of updates on all six paths above. AdamW clipped 87–89% of D512 updates and 28–30% of D1024 updates. Global clipping therefore matters to these comparisons. The [pre-clip measurements](norms.csv) include the tied embedding and normalization parameters. The local replays above include the actual clipping operation.

## Cost of the same four settings

| Width | Optimizer | F+B vs MX | Full update vs MX | ≥1.30× groups | MX ms | NV ms | NV optimizer ms | Setup peak MX / NV, MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | AdamW | 1.345× | 1.303× | 12/12 | 6.50 | 4.98 | 0.62 | 1,309 / 1,143 |
| 1024 | AdamW | 1.536× | 1.437× | 12/12 | 22.86 | 15.91 | 2.89 | 4,115 / 3,777 |
| 512 | Muon + AdamW | 1.347× | 1.216× | 0/12 | 8.17 | 6.71 | 2.50 | 1,153 / 992 |
| 1024 | Muon + AdamW | 1.524× | 1.256× | 0/12 | 32.21 | 25.63 | 13.21 | 3,371 / 3,026 |

The smallest D512 AdamW pass was 1.30047×. The margin is fragile. These are complete updates on two HOME RTX 5090s, with one device per optimizer. Phase times sample one update per window. Peaks measure incremental allocation during setup in a shared process. [Timing groups](groups.csv) · [Phase medians](phases.csv)

For the Muon selections, reaching 1.30× would take about 0.43 ms and 0.88 ms saved exclusively on the NVFP4 step. Cutting the same time from both formats would require about 1.88 ms and 3.80 ms, respectively. If the original times are M and N, solving (M − s) / (N − s) = 1.30 gives s = (1.30 N − M) / 0.30. This calculation uses median paired gaps and assumes the rest of the step remains unchanged.

## Estimated equal training time

All 12 MXFP8 trajectories reproduced the original 1,500 updates exactly. Evaluate them directly at the steps affordable at each NVFP4 run’s measured update rate, rounding up in favor of MXFP8. The table reports the selected runs’ native NVFP4 scores minus MXFP8. The last column averages loss differences at three matched times on the smaller validation window.

| Width | Optimizer | Equal-token Δ loss | Equal-time Δ loss | Equal-time Δ accuracy, pp | Three-check Δ loss |
|---|---|---:|---:|---:|---:|
| 512 | AdamW | +0.00164 | −0.06899 | +2.010 | −0.06220 |
| 1024 | AdamW | +0.00359 | −0.08180 | +2.457 | −0.08676 |
| 512 | Muon + AdamW | +0.01129 | −0.02656 | +0.655 | −0.01133 |
| 1024 | Muon + AdamW | +0.00766 | −0.03385 | +0.902 | −0.01592 |

All 66 timed NVFP4 comparisons, including standard NVFP4, had lower loss on the larger window at estimated equal time. These comparisons share seeds and reference trajectories. They assume the measured throughput persists, exclude setup and use the original schedule throughout. NVFP4 saw more training bytes at equal time. Fixed-token parity remains open. [Per-seed time budgets](clock.csv)
