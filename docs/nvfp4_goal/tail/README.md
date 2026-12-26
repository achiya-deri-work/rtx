# Does higher forward precision help in the final four blocks?

**Follow-up** · [Scale interactions, projection pairs and expert errors](grid/README.md) · [Three times the training targets and paired step timings](long/README.md) show that the short 16-block advantage faded. Keep ordinary NVFP4 as the control.

[Eight-block comparison](screen/index.html) · [Sixteen-block comparison](deeper/index.html) · [Design and reproduction](protocol.md) · [Results by seed](screen/paired.csv) · [All 30 policies](screen/summary.csv) · [Layer statistics](screen/layers.csv)

**At 16 blocks, upgrading only V, O and down in the last four blocks reduced late loss on both seeds with ordinary prenorm.** Neither precision delivered a consistent accuracy improvement. The eight-block screen favored a different residual rule.

These are short Muon training experiments on dense causal byte decoders. Each seed saw the same 4,096,000 training targets and 65,536 held-out targets. The comparison changes only selected projection forwards, residual rules or initialization. Every run has RMS prenorm and QK norm. Q/K and gate/up remain NVFP4, and the projections and SiTU keep their NVFP4 backward. The [protocol](protocol.md) explains an extra BF16 rounding boundary in the experimental down forward.

### Eight blocks

Late loss averages steps 800, 900 and 1,000. Accuracy and final loss are from step 1,000. The common readout uses the trained weights with BF16 hidden linears and SiTU. All entries average seeds 711 and 712. The small sandwich gain starts at 0.005 on both branches. V/O/D means the value, attention output and FFN down projections in the last four blocks.

| Residual policy | V/O/D | Late loss | Final loss | Accuracy | Common late loss | Final residual RMS |
|---|---|---:|---:|---:|---:|---:|
| Prenorm | NVFP4 | 0.90696 | 0.88260 | 72.495% | 0.90301 | 0.315 |
| Prenorm | MXFP8 | 0.90901 | 0.88368 | 72.493% | 0.90480 | 0.318 |
| Prenorm | BF16 | 0.90656 | 0.88178 | 72.563% | 0.90233 | 0.308 |
| Prenorm, FP32 residual | NVFP4 | 0.90852 | 0.88390 | 72.620% | 0.90336 | 0.319 |
| Unit sandwich | NVFP4 | 0.90654 | 0.87939 | 72.694% | 0.90193 | 4.937 |
| Small sandwich | NVFP4 | 0.90784 | 0.88342 | 72.543% | 0.90338 | 0.096 |
| Small sandwich, FP32 residual | NVFP4 | 0.90608 | 0.88328 | 72.495% | 0.90181 | 0.097 |
| Small sandwich, FP32 residual | MXFP8 | 0.90447 | 0.87963 | 72.720% | 0.90077 | 0.096 |
| Small sandwich, FP32 residual | BF16 | 0.90415 | 0.88033 | 72.673% | 0.90034 | 0.096 |

Both combined arms improve late loss against prenorm on both seeds. Relative to **the same sandwich and FP32 residual control**, the benefit shrinks to 0.00161 for MXFP8 and 0.00193 for BF16. Those comparisons split one seed each way. The ranking also depends on the metric. Unit sandwich wins final loss, BF16 plus small sandwich wins late loss and MXFP8 plus small sandwich wins final accuracy. Two seeds with many comparisons cannot reliably separate those choices.

### Which projections?

The values below are changes in mean late loss against plain NVFP4 prenorm with BF16 residuals. Negative favors the upgrade. Individual projection tests use the final four blocks. For V, Q/K remain inside the original NVFP4 product and the backward still covers fused QKV.

| Protected forwards | MXFP8 | BF16 |
|---|---:|---:|
| Down | +0.00251 | +0.00178 |
| O | +0.00225 | +0.00022 |
| V | +0.00198 | +0.00007 |
| O and down | +0.00188 | +0.00229 |
| V/O/D, one block | +0.00130 | +0.00209 |
| V/O/D, two blocks | +0.00183 | +0.00145 |
| V/O/D, three blocks | +0.00002 | +0.00053 |
| V/O/D, four blocks | +0.00205 | −0.00040 |

The two direct residual writers alone showed no mean benefit. Upgrading more blocks had no consistent effect. This experiment covers three specific projections in short training. It cannot determine whether longer pretraining needs a higher-precision tail, including Q/K, gate/up or backward.

### Initialization and LayerScale

- Multiplying an ordinary branch by 0.005 made the first attention contribution about 0.00007 RMS. Normalizing that branch first gave 0.00499 RMS. Initializing LayerScale once per branch to match 0.005 RMS on the first training batch required gains of 0.231–0.396. This reduced the late-loss penalty from +0.12876 to +0.00970. FP32 residuals gave +0.12712 and +0.00969 respectively. The matched control still lost on both seeds.
- Stronger O/down initialization helped early. At update 100, loss fell from 2.2332 at sigma 0.005 to 2.0825 at 0.00125 and 2.0762 at 0.0005. By update 1,000 the final residual RMS had grown to 0.297 and 0.299 versus 0.315. Mean late loss worsened by 0.00347 and 0.00543. Direct learned sandwich gains controlled the residual for longer.
- The prenorm control and combined arms clipped the global gradient norm every step at threshold 1. This limits how far these results generalize to other optimizer recipes. The gain and residual measurements are available at every validation in the [layer table](screen/layers.csv).

### Sixteen blocks

Repeat the control and five selected policies on the same data with depth doubled. The protected region is now one quarter of the stack. These are fresh matched runs with unchanged width, optimizer and token count. [Depth summary](deeper/summary.csv) · [Paired seeds](deeper/paired.csv) · [Gain trajectories](deeper/layers.csv)

| Residual policy | V/O/D | Late loss | Final loss | Accuracy | Common late loss | Final residual RMS |
|---|---|---:|---:|---:|---:|---:|
| Prenorm | NVFP4 | 0.88801 | 0.86366 | 73.193% | 0.88428 | 0.482 |
| Prenorm | MXFP8 | 0.88598 | 0.86313 | 73.164% | 0.88294 | 0.489 |
| Prenorm | BF16 | 0.88687 | 0.86260 | 73.156% | 0.88318 | 0.481 |
| Small sandwich, FP32 residual | NVFP4 | 0.89668 | 0.87287 | 72.836% | 0.89332 | 0.128 |
| Small sandwich, FP32 residual | MXFP8 | 0.89656 | 0.87269 | 72.939% | 0.89303 | 0.127 |
| Small sandwich, FP32 residual | BF16 | 0.89579 | 0.87417 | 72.787% | 0.89289 | 0.127 |

The combined policies that led the eight-block screen lose to ordinary NVFP4 prenorm at 16 blocks on both seeds. With regular prenorm, the four-block MXFP8 and BF16 upgrades improve late loss for each seed. The common BF16 readout retains a smaller improvement. At the single final evaluation each upgrade wins one seed and loses one, and mean accuracy is slightly lower. The [pair follow-up](grid/README.md) separates V + O, V + down, and O + down at this depth.

**Gain evolution.** In the all-NVFP4 small sandwich with FP32 residuals, average first and last FFN gain RMS ended at 0.00408 and 0.04404 at eight blocks. At 16 blocks they reached 0.00235 and 0.03253. Every FFN started at the same value within each depth. The last FFN acquired a much larger gain in both architectures. This observation alone does not establish greater sensitivity to quantization.

**Decision.** Keep ordinary prenorm as the baseline for this recipe. Both candidates were subsequently checked over 12.288M targets. Neither justified a fixed last-four policy. A small loss change on two seeds, near-universal clipping, and the opposite ranking of sandwich policies at the two depths leave the choice experimental. These dense trials cannot establish the effect on routed experts.
