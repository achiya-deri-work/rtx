# SiTU backward rounding at D1024

[Protocol](protocol.md) · [Summary](summary.csv) · [Individual seeds](seeds.csv) · [Paired timing](groups.csv) · [Learning curves](curves.csv) · [Update traces](trace.csv) · [D512 and D1024](widths.csv)

**Nearest E4M3 rounding for SiTU gradient scales reduced mean loss at both widths. The remaining Muon gap is substantial.** The D1024 study repeated the [D512 experiment](../directions/gradients/streams/README.md) with the wider eight-block 96.8M bidirectional encoder. Keep the randomized Hadamard signs, attention projections, optimizer recipes and forward quantization fixed. All results below use RMS prenorm and QK RMSNorm.

## Learning after 1,500 updates

Mean validation loss in nats per masked byte on the separate 157,696-target window. The common readout evaluates all learned weights using the MXFP8 graph. Both NVFP4 variants use NVFP4 forward and backward for QKV, O and both SiTU linears, with BF16 attention. The MXFP8 reference changes all four linears in both directions.

| Optimizer | Training | Native loss | Common loss | Native accuracy | Updates vs MXFP8 |
|---|---|---:|---:|---:|---:|
| AdamW | MXFP8 | 0.44097 | 0.44097 | 86.644% | 1.000× |
| AdamW | NVFP4 stochastic | 0.44810 | 0.44712 | 86.483% | 1.433× |
| AdamW | NVFP4 nearest | 0.44587 | 0.44504 | 86.431% | 1.437× |
| Muon + AdamW | MXFP8 | 0.38014 | 0.38014 | 88.393% | 1.000× |
| Muon + AdamW | NVFP4 stochastic | 0.38937 | 0.38680 | 88.145% | 1.255× |
| Muon + AdamW | NVFP4 nearest | 0.38800 | 0.38501 | 88.151% | 1.258× |

Changing only SiTU backward scales recovered 31% of the AdamW native loss gap and 15% of the Muon gap at D1024. Mean accuracy moved by −0.052 and +0.007 percentage points respectively. The benefit on loss persisted under common evaluation. The smaller held window gave lower mean loss over the final four checks by 0.00180 and 0.00108.

| Nearest minus stochastic loss | Seed 741 | Seed 742 | Seed 743 | Mean |
|---|---:|---:|---:|---:|
| D512 AdamW | −0.00074 | −0.00306 | −0.00536 | −0.00305 |
| D1024 AdamW | −0.00125 | −0.00726 | +0.00181 | −0.00223 |
| D512 Muon | −0.00120 | −0.00468 | +0.00273 | −0.00105 |
| D1024 Muon | −0.00210 | +0.00099 | −0.00300 | −0.00137 |

Nine of 12 pairs improved across both widths. D512 was exploratory and D1024 repeats the same seeds and data. The paired differences show sensitivity to the seed. Keep the current production defaults.

## Throughput and stability

All 12 MXFP8 and stochastic NVFP4 controls reproduced their complete training histories and validation checks. The 18 training runs processed 8,192 positions per update on two HOME RTX 5090s. Nearest improved throughput against standard NVFP4 by 0.25% on AdamW and 0.18% on Muon. All 24 paired groups favored nearest, with gains ranging from 0.09% to 0.41%. Only AdamW passed the full-update 1.30× MXFP8 threshold, in all 12 groups for each NVFP4 variant. The speed comparison uses the original convergence schedules with batched Muon and inline scale handling. See the [separate retuning study](../refresh/rounding/README.md) for the faster Muon schedule.

At the nearest variant's training time, its mean loss over the last four evaluations was 0.02730 lower than MXFP8 on AdamW and 0.00526 higher on Muon. The last evaluation alone reversed both signs. This comparison uses the smaller 19,712-target window and the first MXFP8 checkpoint at or beyond each NVFP4 elapsed time. A single endpoint is a poor guide to matched-time progress in these runs.

All three Muon variants clipped every update. The median of per-seed median pre-clip norms was 2.27 for MXFP8, 2.39 for stochastic and 2.37 for nearest. For AdamW it was 0.819, 0.828 and 0.811. The global norm includes the tied embedding and normalization parameters. It cannot identify a local change in V or O.

## Where the updates diverge

At 25 steps on each trajectory, recompute one optimizer update from identical NVFP4 weights, optimizer state, batch and forward values. Compare against an MXFP8 backward reference. The table uses the median relative L2 discrepancy over 33 observations per width and optimizer from step 384 onward. Each comparison pools all hidden matrices. [The protocol](protocol.md) explains the aggregation difference from earlier figures and how the reference is built.

| Stage | D512 Muon | D1024 Muon | D512 AdamW | D1024 AdamW |
|---|---:|---:|---:|---:|
| Raw gradients | 20.84% | 22.22% | 16.73% | 15.85% |
| First moment | 7.55% | 7.37% | 7.62% | 7.31% |
| Nesterov input | 13.03% | 13.08% | — | — |
| Newton–Schulz output | 35.86% | 31.56% | — | — |
| FP32 master update | 37.43% | 33.27% | 9.06% | 8.47% |

At D1024, the median discrepancy grew by a factor of 2.41 across the Muon solver. The final update norm ratio was 1.003. Computing the magnitude change for each logical matrix separately leaves 99.93% of squared update disagreement attributable to direction. SiTU accounted for 76.9% of squared master-update disagreement, V for 7.0% and O for 4.1%. O accounted for 39.5% before the optimizer. These fractions include matrix size.

Nearest SiTU scales moved the raw gradients and FP32 updates closer to the reference in 33 of 33 late observations for each optimizer. The median paired reduction in FP32 update error was only 0.48% for Muon and 0.71% for AdamW. The consistent local effect did not guarantee lower loss on every seed.

## Early V-head spikes

The [individual matrix statistics](heads.csv) show a short interval of V gradient inflation that pooling over heads obscures. Compare the L2 norm of each NVFP4 unscaled weight gradient with the corresponding MXFP8 backward gradient. Count the same head at different sampled steps separately.

| Muon width | V ratios above 1.10× | Sampled steps with spikes | Peak V ratio | Late V p99 | Late O p99 |
|---|---:|---|---:|---:|---:|
| D512 | 274 / 3,600 | 12–64 | 1.535× | 1.042× | 1.007× |
| D1024 | 258 / 9,600 | 8–48 | 1.317× | 1.042× | 1.007× |

Both maxima occurred at step 32. The D1024 maximum was block 8, V head 10 on seed 741, with norm 0.01646 rising to 0.02167. No late V head exceeded 1.10× at either width. No D1024 O matrix exceeded 1.022× across all 600 Muon observations.

For each sampled step through 256, select V heads whose raw gradient norm exceeded 1.10×. [Summing squared errors](spikes.csv) over those same heads and steps accounts for 1.20% of all hidden Muon update disagreement at D512 and 0.53% at D1024. The metric captures local changes within a step. It cannot exclude longer-term effects of early differences on learning. The larger persistent discrepancy remains in SiTU and the Muon solver.
