# The early D512 slowdown is concentrated in the output projection's input gradient

[Interactive comparison](index.html) · [Experiment and controls](protocol.md) · [Gradient ranking](ranking.csv) · [Per-seed interventions](screen.csv) · [Final scores](seeds.csv) · [Training checkpoints](checks.csv) · [Timing groups](groups.csv) · [Raw windows](windows.csv) · [Summary](summary.csv)

**Using MXFP8 only for O dX on updates 13–160 reduced final validation loss on all six pairs.** At the same 1,500 updates it recovered 77% of the mean AdamW loss gap and 19% of the Muon gap relative to MXFP8 training. It left a positive gap on every seed. Keep the change experimental. Muon missed the 1.25× target in the three timing groups that used MXFP8 O dX.

Here O dX is the gradient sent from the attention output projection into the attention core. If the core returns A and the projection computes Y = A Wᵀ, then dA = dY W. This experiment changes the arithmetic of that product. The O weight gradient, all forward projections, prenorm, QK norm, attention core, SiTU and optimizer remain unchanged. The [earlier V analysis](../../../directions/gradients/angle/README.md) explains how errors in dA reach V. It does not establish that V alone explains the learning benefit.

[Follow-up with optimized packing and three independent AdamW seeds](columns/README.md) recovered 44% of the average loss gap. Two seeds improved and one regressed. The 77% estimate above is exploratory.

## Which gradients mattered?

We restored the same model and optimizer state at step 12 and tested 14 masks per optimizer and seed. Entries are mean changes in validation loss at step 160 relative to standard NVFP4. Negative values mean improvement. Input gradients propagate into earlier layers and thus also change their subsequent weight gradients.

| MXFP8 local derivatives on updates 13–160 | AdamW | Muon + AdamW |
|---|---:|---:|
| All eight | −0.15730 | −0.10332 |
| All dX | −0.14655 | −0.07039 |
| All dW | −0.01168 | −0.04233 |
| All QKV and O | −0.14777 | −0.08824 |
| All SiTU | +0.00127 | −0.01227 |
| **O dX** | **−0.14809** | **−0.06557** |
| QKV dX | +0.01101 | +0.00713 |
| SiTU dX | +0.00243 | +0.00868 |
| QK dW | +0.03391 | −0.00273 |
| V dW | −0.00206 | +0.00655 |
| O dW | −0.00232 | −0.01328 |
| Gate/up dW | −0.00706 | −0.00419 |
| Down dW | +0.01134 | −0.00868 |

O dX alone recovered 94% and 63% of the gains from changing all eight groups at step 160. These effects interact. The Muon weight gradients together helped more than any individual dW change. The isolated SiTU dX change raised Muon loss on all three seeds. Large local gradient differences are therefore insufficient for choosing precision.

## Does the improvement last?

The follow-up computed one forward and one product per required gradient. Its first 160 training readings matched the selected diagnostic exactly. At step 160 the two interventions split from identical weights, optimizer state and RNG. The short arm resumed regular NVFP4 and the other continued using MXFP8 O dX. Native loss and accuracy use 315,392 hidden targets from the middle of the same shard. The common readout evaluates the trained weights in one MXFP8 graph.

| Optimizer | MXFP8 use | Native loss | Accuracy | Common loss | Paired speed | Groups ≥1.25× |
|---|---|---:|---:|---:|---:|---:|
| AdamW | All projections | 0.53376 | 84.093% | 0.53376 | 1.000× | — |
| AdamW | None | 0.55736 | 83.335% | 0.55475 | 1.356× | 12/12 |
| AdamW | O dX 13–160 | 0.53917 | 83.897% | 0.53651 | 1.355× | 12/12 |
| AdamW | O dX 13–1,500 | 0.53859 | 83.950% | 0.53601 | 1.332× | 12/12 |
| Muon + AdamW | All projections | 0.49001 | 85.285% | 0.49001 | 1.000× | — |
| Muon + AdamW | None | 0.50904 | 84.737% | 0.50394 | 1.256× | 12/12 |
| Muon + AdamW | O dX 13–160 | 0.50543 | 84.820% | 0.49959 | 1.255× | 9/12 |
| Muon + AdamW | O dX 13–1,500 | 0.50636 | 84.813% | 0.50055 | 1.240× | 0/12 |

The short arm reduced mean AdamW loss by 0.01820 with paired sample SD 0.01353. The individual changes were −0.03040, −0.00365 and −0.02054. For Muon the mean reduction was 0.00361 with SD 0.00207. Native accuracy improved on five of six pairs. The common readout retained the loss improvement on all six. The two formats still differ by 0.00275 for AdamW and 0.00958 for Muon under the common readout. The same three seeds informed the intervention choice, so this is exploratory evidence.

## Costs and limits

Using MXFP8 O dX throughout the timed interval raised median sampled backward time from 3.002 to 3.087 ms with AdamW and 2.888 to 2.970 ms with Muon. Forward changed by less than 1 µs in both comparisons. Packing still produces unused NVFP4 dX operands. Removing that work is the next kernel target. The short schedule needs a second compiled graph and a handoff in this benchmark.

All controls reproduced their archived 1,500 updates. Every optimizer state was finite. Each timed window includes host work between the beginning and end of a call to advance training. One window per seed pair ending at step 160 had 317–537 ms more wall time than CUDA time, on different arms. The source of these stalls is unresolved. No samples were discarded.

The paired speeds above use within-group medians. For the short arm the median of three total time ratios across 1,488 measured updates was **1.355× AdamW and 1.207× Muon** including the observed stalls. The corresponding CUDA ratios were 1.355× and 1.254×. Timings exclude graph setup, state transfer, evaluation and the first 12 updates. The timing study cannot establish an end-to-end deployment speedup including these costs.
