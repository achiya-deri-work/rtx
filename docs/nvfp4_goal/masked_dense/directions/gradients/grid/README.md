# Does more accurate SiTU gate/up quantization stabilize training?

[Protocol](protocol.md) · [Scale choices](grid.csv) · [All local observations](samples.csv) · [Training](scores.csv) · [Pre-clip norms](norms.csv) · [Timing](timings.csv) · [Original gradient trace](../trace/README.md)

**The six-scale search improved the local SiTU derivative in all 144 learned block observations. That improvement alone did little for training.** Under Muon, changing just the returned MLP value while keeping the original backward saves gave the strongest validation result in this experiment. That diagnostic computes two forwards. Keep the standard packer.

## Validation at equal tokens

Each entry averages three seeds after 1,500 updates of the six-block D512 bidirectional encoder. Lower loss in nats per masked byte is better. The evaluation uses 157,696 held-out targets. Wins compare each seed with the native NVFP4 control under the same optimizer. All six interventions change only SiTU. The [MXFP8 reference](../../means.csv) also changes the attention projections.

| Gate/up treatment | AdamW loss | Wins | Muon loss | Wins |
|---|---:|---:|---:|---:|
| MXFP8 reference | 0.48164 | — | 0.43686 | — |
| NVFP4 4/6 | 0.48820 | — | 0.45065 | — |
| 4/6 with ×1.006 gain | 0.48455 | 3/3 | 0.45267 | 0/3 |
| Four scales | 0.48424 | 2/3 | 0.45007 | 2/3 |
| Six scales | 0.48370 | 2/3 | 0.44883 | 2/3 |
| Six scales with ×1.012 gain | 0.48856 | 1/3 | 0.45220 | 1/3 |
| Six scales only for derivative point | 0.48911 | 1/3 | 0.45137 | 1/3 |
| Six scales only for forward value | 0.48548 | 2/3 | 0.44640 | 3/3 |

The Muon forward-only deltas were −0.00679, −0.00519 and −0.00077. Accuracy rose from 86.279% to 86.414%. With all weights evaluated through MXFP8, loss fell from 0.44559 to 0.44151, again on all three seeds. On the smaller validation window only one seed improved over the final four checks on average. The single-forward six-scale variant improved two seeds per optimizer on the large window and regressed on seed 743 for both. These are exploratory comparisons on one model and data shard.

The [earlier BF16 intervention](../paths/README.md) replaced the saved derivative point with a fresh BF16 projection. This experiment keeps the projection in NVFP4. It also distinguishes a local derivative change from changing the forward signal seen by all later blocks. The full six-scale variant changes both, along with the packed operands reused in backward. Their learning effects need not add.

## Local derivative error and training stability

The ratios below divide the relative L2 error by the standard 4/6 error at identical weights and inputs. For dX and gate/up dW only the SiTU derivative point changes in an otherwise FP32 calculation. The MLP output uses the actual NVFP4 path. Each cell is a median over 72 observations.

| Optimizer | Scales | SiTU Jacobian | dX | Gate/up dW | MLP output |
|---|---:|---:|---:|---:|---:|
| AdamW | 4 | 0.978 | 0.976 | 0.978 | 0.965 |
| AdamW | 6 | 0.936 | 0.941 | 0.937 | 1.020 |
| Muon | 4 | 0.979 | 0.979 | 0.980 | 0.989 |
| Muon | 6 | 0.931 | 0.934 | 0.935 | 0.973 |

With six scales, the median Jacobian error fell from 11.85% to 11.02% under Muon. The gate/up projection coefficient relative to FP32 moved from 0.9935 to 0.9880. Correcting that average attenuation with a constant multiplier made the six-scale mean loss worse for both optimizers.

Across 4,500 Muon updates per arm, the native pre-clip norm had median 4.61, p95 9.75 and peak 17.98. The six-scale run measured 4.61, 9.97 and 17.21. Every Muon variant peaked at seed 741, step 170. The control and forward-only variant both clipped 99.69% of updates. Their final 300-step medians were 3.44 and 3.47. The direction differences seen in the [optimizer trace](../trace/README.md) remain the more useful diagnostic.

## Cost on two HOME RTX 5090s

The isolated 8,192-token SiTU columns are speedups over the matched MXFP8 layer on the specified board. The optimizer applies only to the complete update. The last column compares training throughput against standard NVFP4 on that board.

| Board and optimizer | Scales | Forward | Backward | Update vs MXFP8 | Change vs NVFP4 |
|---|---:|---:|---:|---:|---:|
| GPU 0 AdamW | 2 | 1.765× | 1.347× | 1.268× | — |
| GPU 0 AdamW | 4 | 1.725× | 1.351× | 1.266× | −0.18% |
| GPU 0 AdamW | 6 | 1.679× | 1.359× | 1.262× | −0.41% |
| GPU 1 Muon | 2 | 1.769× | 1.357× | 1.196× | — |
| GPU 1 Muon | 4 | 1.719× | 1.374× | 1.193× | −0.33% |
| GPU 1 Muon | 6 | 1.675× | 1.371× | 1.190× | −0.50% |

All six timed arms per board matched their own training histories through update 524. The packer changes forward work. Backward uses the same kernel schedule, so the small timing variations in backward provide little evidence of a speed benefit. The full six-scale change recovers about 13% of the Muon gap on the larger window. Neither the fixed-token loss nor the 1.30× complete-update target is resolved here.
