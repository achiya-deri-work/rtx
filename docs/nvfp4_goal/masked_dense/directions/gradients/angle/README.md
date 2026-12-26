# The early V gradient spikes start in the O projection backward

[Protocol and reproduction](protocol.md) · [V head comparisons](spikes.csv) · [First 64 updates](early.csv) · [Local SiTU derivatives](local.csv) · [Matched optimizer steps](replay.csv) · [Learning](summary.csv) · [Seeds](seeds.csv) · [Update timings](timing.csv) · [Layer timings](layers.csv)

**Changing only the input gradient of the attention output projection to MXFP8 removed all early V norm spikes over 1.10× on the sampled D512 states.** Muon amplified differences in direction later in training. These observations concern different parts of the backward pass. Keep the current defaults.

## Why O affects V

For one attention block write A = P V and Y = A Wₒᵀ. With the forward fixed, the gradient entering attention is dA = dY Wₒ, and the value gradient is dV = Pᵀ dA. Thus the O projection's input gradient reaches the V weight gradient through attention. The O **weight** gradient dWₒ = dYᵀ A updates a separate parameter. The intervention changes the former and preserves the precision of the latter. The O switch covers all blocks, so it can also change gradients arriving from later layers.

Using the [full dX factorial](../paths/README.md), hold the pre-update weights, optimizer, batch and NVFP4 forward fixed. Compare every raw V weight gradient to its MXFP8 backward counterpart. Each optimizer has 1,440 sampled head instances through step 64, with repeated observations across ten steps and three seeds. Identify heads above 1.10× in the baseline, then examine those same instances for each switch. Every dW stays NVFP4. The final column measures the remaining squared V discrepancy on the original flagged instances.

| Optimizer | dX changed to MXFP8 | Original spikes remaining | New spikes | Pooled norm ratio | Squared discrepancy remaining |
|---|---|---:|---:|---:|---:|
| Muon | None | 274 | 0 | 1.1551 | 100% |
| Muon | SiTU | 244 | 42 | 1.1512 | 101.6% |
| Muon | QKV | 268 | 6 | 1.1546 | 99.9% |
| Muon | O | **0** | **0** | **1.0007** | **3.5%** |
| AdamW | None | 217 | 0 | 1.1533 | 100% |
| AdamW | SiTU | 195 | 40 | 1.1536 | 103.3% |
| AdamW | QKV | 213 | 13 | 1.1540 | 100.1% |
| AdamW | O | **0** | **0** | **1.0043** | **2.2%** |

The different optimizers follow their own trajectories. These are paired comparisons within each trajectory. The threshold selects unusually large gradients and does not measure their contribution to learning. The [previous head analysis](../../../rounding_width/README.md) attributed 1.20% of early D512 squared Muon update disagreement to the flagged V heads through step 256. The O intervention establishes where those spikes enter. It does not identify which quantized operand inside dY Wₒ is responsible.

## Does removing the spikes help training?

For updates 1–64, train with MXFP8 O dX in all six blocks while retaining NVFP4 forward, every NVFP4 weight gradient and all other NVFP4 input gradients. Continue through step 1,500 with standard NVFP4, preserving weights, optimizer state and RNG. The table reports loss in nats per masked byte on 157,696 targets and paired changes from standard NVFP4. Negative changes favor the switch.

| Optimizer | NVFP4 loss | Early O dX switch | Seed 741 Δ | Seed 742 Δ | Seed 743 Δ | Mean Δ |
|---|---:|---:|---:|---:|---:|---:|
| Muon + AdamW | 0.45065 | 0.44846 | −0.00043 | −0.00383 | −0.00231 | −0.00219 |
| AdamW | 0.48820 | 0.48822 | −0.00720 | +0.00466 | +0.00260 | +0.00002 |

The switch recovered **15.9%** of the mean Muon gap to MXFP8 training. Native accuracy improved by 0.058 percentage points. A common MXFP8 evaluator confirmed lower loss on all three Muon seeds, with a mean change of −0.00250. On the smaller validation window, the average of the last four checks improved on all six pairs. AdamW's final larger-window change was essentially zero. The intervention affects every O input gradient throughout the first 64 steps. The gain cannot be assigned entirely to the heads that crossed the threshold. This diagnostic computes duplicate derivatives and has no speed qualification.

## Later update direction

A second study tested a cheaper change with all backward GEMMs still NVFP4. Each thread tries mapping the largest absolute gradient in a 16-value group to either 6 or 4. It retains the FP4 codes with the larger cosine to the original vector before applying the MS-EDEN scale correction. The [implementation](../../../../../../benchmarks/situ_angle.py) works on both randomized Hadamard-transformed SiTU gradients and unrotated output gradients of QKV and O. The separate nearest option rounds SiTU E4M3 gradient scales to nearest and keeps stochastic rounding in the attention projections.

The two-choice rule with stochastic scales reduced local SiTU 1 − cosine against an FP32 reference in 72/72 Muon dX comparisons, 70/72 gate/up dW and 72/72 down dW. Median reductions were 4.5%, 4.2% and 5.3%. The 72 observations include six blocks from three runs at four checkpoints. AdamW improved in all 72 observations for each derivative.

The following replays compare one step at a time with MXFP8 backward on the same NVFP4 forward. Each number is a median relative L2 discrepancy across 33 late Muon observations sampled from step 384 onward. The Nesterov and solver columns refer to the input and output of the five Newton–Schulz iterations. The FP32 column uses actual master changes, including clipping, learning rate and weight decay.

| SiTU scale rounding | New code selection | Raw gradients | Nesterov | Solver | FP32 update |
|---|---|---:|---:|---:|---:|
| Stochastic | None | 20.84% | 13.03% | 35.86% | 37.43% |
| Nearest | None | 20.84% | 12.99% | 35.80% | 37.32% |
| Nearest | SiTU only | 20.50% | 12.81% | 35.37% | 36.76% |
| Nearest | QKV and O only | 20.73% | 12.92% | 35.81% | 37.36% |
| Nearest | Both | 20.34% | 12.79% | 35.32% | 36.75% |

SiTU contributed 74.9% of the baseline squared late Muon update difference, V 7.2% and O 5.7%. These shares include matrix size. With AdamW, the pooled relative update discrepancy was 9.06% for native NVFP4 and 8.75% for the combined change.

The combined change improved the FP32 update comparison in all 33 observations, with a median paired reduction of 1.72%. The median update norm ratio remained 1.001. SiTU alone provided nearly all the late improvement. Changing just QKV and O left 127 of 274 original early Muon spikes and introduced 33 new ones. This is a weaker intervention than using MXFP8 for O dX.

## Independent training

Each row averages seeds 741–743 after 1,500 updates of 8,192 positions on the D512 bidirectional encoder with RMS prenorm, QK RMSNorm and BF16 attention. Native validation loss is in nats per masked byte over 157,696 targets. The two speed columns use complete updates relative to MXFP8. The two isolated arms have separate shorter timing comparisons against nearest in [the summary](summary.csv).

| Gradient packing | AdamW loss | Muon loss | AdamW speed | Muon speed |
|---|---:|---:|---:|---:|
| MXFP8 linears throughout | 0.48164 | 0.43686 | 1.000× | 1.000× |
| NVFP4 control | 0.48820 | 0.45065 | 1.298× | 1.216× |
| Nearest SiTU scales | 0.48515 | 0.44960 | 1.301× | 1.218× |
| Nearest and fixed 4 | 0.48542 | 0.45047 | 1.320× | 1.229× |
| Two choices, stochastic | 0.48411 | 0.44985 | 1.301× | 1.218× |
| Nearest and two choices, SiTU only | 0.48813 | 0.44905 | — | — |
| Nearest and two choices, QKV and O only | 0.48450 | 0.44931 | — | — |
| Nearest and two choices, both | 0.48014 | 0.45060 | 1.304× | 1.221× |
| Nearest and shifted choices 6.5 and 4.25 | 0.50756 | 0.44956 | 1.304× | 1.221× |

The combined two-choice result changed AdamW loss versus standard NVFP4 by −0.01705, −0.00930 and +0.00216. Its mean was slightly lower than MXFP8, including with a common MXFP8 evaluator. The result depends on seed and the choices were explored on the same shard. No parity claim follows. The shifted grid improved local SiTU angular errors yet hurt AdamW loss on all three seeds. The combined rule left Muon loss practically unchanged and missed the 1.30× whole-update target.

Isolated D512 H1280 SiTU at 8,192 tokens reached 1.761–1.762× MXFP8 forward and 1.442–1.460× backward for the combined two-choice variant on the two HOME RTX 5090s. Native NVFP4 reached 1.761–1.764× and 1.450–1.465× respectively. All eight groups cleared both 1.35× targets. The layer timing does not include the projection packers. All test variants and instrumentation live in benchmarks.
