# What changes between random NVFP4 updates?

[Protocol](protocol.md) · [Variance by source](shares.csv) · [All measurements](samples.csv) · [Training scores](scores.csv) · [Pre-clip norms](norms.csv) · [Timing](timing.csv)

**SiTU Hadamard signs account for most of the random variation in Muon updates. Freezing them increased mean validation loss.** Keeping fresh signs and rounding only SiTU gradient scales to nearest lowered mean loss for both optimizers on the larger window. It remains experimental.

## Which source contributes most?

Hold model weights, optimizer state, training batch and forward values fixed. Vary four sources independently. SiTU uses random signs for the Hadamard rotation of both operands in each backward product. QKV and O use stochastic scale rounding without rotation. All three paths keep their NVFP4 element encoding. The first column measures how much of squared disagreement with the MXFP8 backward reference changes with the random stream. The remaining columns divide that random component among the four sources, sharing interactions by averaging across all replacement orders.

| Quantity | Random share of total | SiTU signs | SiTU scale rounding | O scale rounding | QKV scale rounding |
|---|---:|---:|---:|---:|---:|
| AdamW raw gradient | 42.5% | 63.6% | 14.4% | 10.8% | 11.2% |
| AdamW master update | 42.1% | 70.2% | 12.7% | 8.2% | 8.9% |
| Muon raw gradient | 41.6% | 65.3% | 15.2% | 10.7% | 8.8% |
| Muon Nesterov input | 41.8% | 65.3% | 15.2% | 10.7% | 8.8% |
| Muon Newton–Schulz output | 34.9% | 76.0% | 10.6% | 6.6% | 6.8% |
| Muon master update | 41.3% | 81.5% | 8.9% | 4.8% | 4.8% |

These are means of 12 late observations per optimizer at four updates on three seeds. For the Muon master update the allocated sign contribution amounts to **33.6% of total squared disagreement**. When signs alone were resampled with the rounding streams held constant, the change reached 96.4% of the all-stream resampling cost. That number includes interactions with the other streams. No fraction here measures a contribution to loss.

The strongest concentration was in gate/up master updates. Of their squared disagreement 49.0% varied with the random stream. SiTU signs received 90.6% of that variance, or 44.4% of the total. For O and V updates, signs accounted for only 8.0% and 8.8% of the total. Down updates were between them at 37.8%.

All 336 unchanged endpoints of the 2,688 single-step comparisons matched the [previous draw archive](../depth/noise.csv) for every stored gradient and update statistic. The 16 combinations per pair share random inputs. They are controlled comparisons and do not provide 16 independent training samples.

## What happens during training?

Mean loss in nats per masked byte across seeds 741–743. The six-block bidirectional encoder trains for 1,500 updates of 8,192 tokens with RMS prenorm, QK RMSNorm, FP32 rotary tables, BF16 attention and NVFP4 linears. Wins use paired native validation on 157,696 masked targets. All variants modify only SiTU backward in the six blocks.

| Treatment | AdamW loss | Wins | Muon loss | Wins |
|---|---:|---:|---:|---:|
| Fresh signs, stochastic scales | 0.48820 | — | 0.45065 | — |
| Freeze all signs | 0.49463 | 0/3 | 0.45204 | 1/3 |
| Freeze input-gradient signs | 0.49399 | 1/3 | 0.45238 | 1/3 |
| Freeze weight-gradient signs | 0.48489 | 2/3 | 0.45307 | 0/3 |
| Hadamard with all signs positive | 0.48591 | 3/3 | 0.45205 | 1/3 |
| Fresh signs, nearest SiTU scales | 0.48515 | 3/3 | 0.44960 | 2/3 |

Nearest scale rounding improved AdamW loss by 0.00074, 0.00306 and 0.00536. Muon improved by 0.00120 and 0.00468 and regressed by 0.00273. The respective mean losses fell by 0.00299 and 0.00110 under common MXFP8 evaluation. Native accuracy rose by 0.120 and 0.042 percentage points. The final four checks on the smaller validation window improved on two seeds per optimizer. At its final checkpoint only one Muon seed improved.

Pre-clip norms remained comparable. For Muon the mean of the three per-seed medians was 4.61 with the control and 4.56 with nearest. The maximum rose from 17.98 to 18.96. Both clipped about 99.7% of updates. Freezing signs makes a particular quantization basis recur across updates. A smaller resampling cost at a fixed state does not guarantee more accurate learning.

## Throughput with the optimized training graph

Mean loss and throughput use different experiments. Each [timing](timing.csv) compares complete updates on seed 741 with the eviction hint and inline rounding enabled for every NVFP4 arm. The nearest variant uses a constant threshold in the CuTe partner pack. Every arm reproduced its original history for 524 updates.

| Treatment | AdamW vs MXFP8 | Muon vs MXFP8 | AdamW groups ≥1.30× | Muon groups ≥1.30× |
|---|---:|---:|---:|---:|
| Fresh signs, stochastic scales | 1.2986× | 1.2165× | 1/4 | 0/4 |
| Fixed signs | 1.3000× | 1.2158× | 1/4 | 0/4 |
| Fixed input-gradient signs | 1.2993× | 1.2160× | 0/4 | 0/4 |
| Fixed weight-gradient signs | 1.2987× | 1.2170× | 0/4 | 0/4 |
| Hadamard with all signs positive | 1.3016× | 1.2166× | 4/4 | 0/4 |
| Fresh signs, nearest SiTU scales | 1.3002× | 1.2169× | 2/4 | 0/4 |

The nearest variant changed throughput against the optimized NVFP4 control by +0.13% with AdamW and +0.04% with Muon. Both comparisons spanned gains and losses between groups. The all-positive variant cleared 1.30× for AdamW in this run, but lost on all three seeds on the mean of the last four small-window evaluations. Its larger-window Muon loss also rose.

Keep the production settings. Test nearest SiTU gradient scale rounding at another width before considering a policy change. On D512 the larger-window loss still exceeds the [MXFP8 reference](../../means.csv) by 0.00351 with AdamW and 0.01274 with Muon.
