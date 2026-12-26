# Adjacent scale codes in the D512 projection pack

The extra codes reduced native final loss by 0.00011 on average and increased common BF16 loss by 0.00003. The arithmetic remains benchmark-only. These runs finished before the cooperative dX change. They do not qualify its performance.

[Paired records](pairs.csv) · [Summary](summary.csv) · [Frozen margins](../../duration/margins.json)

| QKV and O arithmetic | Final loss | Accuracy | Final loss gap | Late gap | BF16 loss gap |
|---|---:|---:|---:|---:|---:|
| MXFP8 | 0.83033 | 74.701% | — | — | — |
| Direct NVFP4 | 0.83544 | 74.475% | +0.00511 | +0.00558 | +0.00358 |
| Direct with adjacent scales | 0.83533 | 74.530% | +0.00499 | +0.00548 | +0.00361 |

The extra fit tries both neighbors of each E4M3 scale from the 4 and 6 grids for X and W. Each 16-value block retains the smallest squared error. Ties keep the first candidate. Direct stochastic MS-EDEN backward is unchanged. Seed pairs 711–714 all ran on HOME GPU 1 using a D512, six-layer, 18.23M decoder, RMS prenorm, QK RMSNorm, BF16 attention, NVFP4 SiTU, grouped five-iteration Muon and AdamW on the other parameters. Each trajectory consumed 12,288,000 TinyStories byte targets across 3,000 updates. Late scores average steps 2,600–3,000. The paired one-sided 95% limits for neighboring scales were +0.00950 loss and −0.315 percentage points accuracy. Both missed the earlier +0.00166 and −0.121 point thresholds. These seeds share one data order.

Each arm records initial weights, data, validation split, optimizer settings and RNG hashes. The [report](../../../../../benchmarks/report_projection_transfer.py) requires agreement across the matched runs. Source hashes describe the original run before formatting and subsequent scheduling additions. The prior [five-iteration replay](../../updates/README.md) and the fresh controls have identical reported means. The [driver](../../../../../benchmarks/train_projection_transfer.py) uses the replay protocol with eight warmup steps and 2,992 complete CUDA Graph updates. Results are archived under the strategy, then the precision label used by the shared training harness.
