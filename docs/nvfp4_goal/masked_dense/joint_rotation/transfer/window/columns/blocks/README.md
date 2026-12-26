# Which blocks benefit from more precise output gradients?

[Interactive subset explorer](index.html) · [Training and replay protocol](protocol.md) · [Fresh scores](summary.csv) · [Per-seed results](seeds.csv) · [Timing groups](groups.csv) · [Raw windows](windows.csv)

For the D512 bidirectional encoder, each selected block uses MXFP8 for the gradient sent from the output projection back into attention on updates 13–160. The forward and output projection weight gradient remain NVFP4. RMS prenorm, QK RMSNorm, FP32 RoPE, BF16 attention and the optimizer recipes stay fixed. The earlier [mixed backward study](../README.md) found that changing all six blocks missed the Muon throughput target during this interval.

## Confirmation on fresh seeds 911–913

**Both two-block schedules passed 12 of 12 speed groups, including all three during the intervention.** Each reduced average loss but regressed on one seed. Keep them experimental. The fixed-token gap against the complete MXFP8 model remains open.

| Optimizer | O input gradient on updates 13–160 | Final loss | Accuracy | Common loss | Speed vs MXFP8 | Active speed | Groups ≥1.25× |
|---|---|---:|---:|---:|---:|---:|---:|
| AdamW | Full MXFP8 model | 0.51816 | 84.499% | 0.51816 | 1.0000× | 1.0000× | — |
| AdamW | Standard NVFP4 | 0.52576 | 84.248% | 0.52311 | 1.3563× | 1.3600× | 12/12 |
| AdamW | All six | 0.52449 | 84.333% | 0.52175 | 1.3547× | 1.3447× | 12/12 |
| AdamW | **Blocks 2 + 5** | **0.52182** | **84.427%** | **0.51933** | **1.3558×** | **1.3532×** | **12/12** |
| Muon | Full MXFP8 model | 0.47497 | 85.656% | 0.47497 | 1.0000× | 1.0000× | — |
| Muon | Standard NVFP4 | 0.49133 | 85.180% | 0.48616 | 1.2564× | 1.2567× | 12/12 |
| Muon | All six | 0.48377 | 85.427% | 0.47861 | 1.2550× | 1.2468× | 9/12 |
| Muon | **Blocks 3 + 6** | **0.48552** | **85.378%** | **0.48062** | **1.2550×** | **1.2530×** | **12/12** |

All four policies per optimizer ran 1,500 updates on each seed, with matched initialization, training bytes and hidden targets. The 315,392-target final evaluation window was separate from the earlier studies. Common loss uses the MXFP8 evaluator for every set of learned weights. During the active interval all six Muon substitutions missed the speed gate on each seed. The two-block schedule passed with a minimum of 1.25254×, a small margin on this device. The median total wall ratios including handoff were 1.3549× for AdamW and 1.2552× for Muon. Setup, the initial 12 steps and evaluation are excluded. No measured window had more than 1 ms excess wall time over its GPU interval.

| Final loss change from standard NVFP4 | Seed 911 | Seed 912 | Seed 913 | Mean MXFP8 gap recovered |
|---|---:|---:|---:|---:|
| AdamW blocks 2 + 5 | +0.00211 | −0.00313 | −0.01079 | 51.8% |
| AdamW all six | +0.00892 | −0.00362 | −0.00911 | 16.7% |
| Muon blocks 3 + 6 | −0.00801 | +0.00214 | −0.01158 | 35.5% |
| Muon all six | −0.00847 | −0.00385 | −0.01038 | 46.2% |

The Muon pair retained 77% of the all-block final loss improvement. Its mean peak global gradient norm before clipping over updates 13–160 fell from 16.56 to 12.14, near the MXFP8 control at 12.35. AdamW's peak rose from 3.59 to 3.81. A lower global peak alone does not explain both results. Early loss also has limited predictive value. All six substitutions improved AdamW development loss at update 160 more than the pair on average, but the pair had lower mean loss on the final holdout.

The first fresh seed per optimizer independently replayed both mixed schedules through update 160 with the diagnostic graph. Every model and optimizer tensor, training history and RNG state matched the corresponding static graph. The remaining seeds used the verified graph construction with new initialization and masks. No public default changed.

## Selection on seeds 751–753

The screen covers every subset of six blocks, each starting from the same NVFP4 state at step 12 within a seed and optimizer. Both endpoint controls reproduced their original histories and scores. Earlier validation loss is averaged across updates 100, 150 and 160. Positive numbers in the tables below mean lower loss relative to NVFP4.

| Optimizer | Best single block | Loss reduction | Selected pair | Loss reduction | All six | Pair as share of all six |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 2 | 0.06855 | 2 + 5 | 0.09997 | 0.17713 | 56.4% |
| Muon + AdamW | 6 | 0.01812 | 3 + 6 | 0.03377 | 0.06133 | 55.1% |

The pairs cleared the selection rule because each single block retained less than 90% of its best pair's improvement. Both selected pairs reduced loss at update 160 on all three selection seeds. Changing which seed was left out changed the best pair every time, although all six omitted-seed checks improved on standard NVFP4. In the AdamW screen, seed 751 contributed 88% of the selected pair's summed gain.

### Contributions depend on the other blocks

| Block, input to head | AdamW alone | AdamW share | Muon alone | Muon share |
|---|---:|---:|---:|---:|
| 1 | +0.00867 | 4.6% | −0.00420 | 6.6% |
| 2 | +0.06855 | 23.5% | −0.00169 | 5.8% |
| 3 | +0.04007 | 18.9% | +0.00127 | 13.0% |
| 4 | +0.03358 | 16.9% | +0.00943 | 21.1% |
| 5 | +0.03344 | 18.8% | +0.00780 | 20.8% |
| 6 | +0.03072 | 17.3% | +0.01812 | 32.7% |

The shares average each block's contribution across all 720 orders of adding the six blocks. The final three blocks account for **74.6% of the Muon gain** and 52.9% with AdamW. Block 6 appeared in every Muon pair selected with one seed omitted. The evidence for one fixed partner is weaker.

For example, Muon blocks 3 and 6 improved loss by 0.03377 together, versus 0.01939 from adding their two standalone effects. The extra 0.01439 almost disappeared when averaged over the 16 settings of the other blocks. This interaction depends on what is already running at higher precision. It does not establish a universal pairing rule.

[All 64 combinations](ranking.csv) · [Per-seed screen](screen.csv) · [Block contributions](attribution.csv) · [Pair interactions](pairs.csv) · [Leave-one-out selection](leave_one_out.csv)
