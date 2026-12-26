# E32 stabilization with QK RMSNorm held fixed

**Keep RMSNorm before each branch.** All three alternatives increased both MXFP8 and NVFP4 validation loss under both optimizers on seed 741. A fixed zero-logit sink was much closer and changed direction between optimizers.

This screen uses the [per-sample controls](../per_sample/README.md), 16 sequences of 512 bytes per update, six blocks, four of 32 experts per token and 1,500 optimizer updates on each trajectory. Each model sees identical masks and initial matrices. The loss is measured in nats per hidden byte over 19,712 held-out targets.

| Optimizer | Change | MXFP8 loss | NVFP4 loss | NVFP4 change vs RMSNorm | Change in NVFP4 penalty |
|---|---|---:|---:|---:|---:|
| AdamW | RMSNorm | 0.53606 | 0.55185 | — | — |
| AdamW | TanhNorm | 0.59954 | 0.59519 | +0.04334 | −0.02014 |
| AdamW | Derf | 0.65033 | 0.65831 | +0.10646 | −0.00781 |
| AdamW | DyT | 0.66524 | 0.67885 | +0.12700 | −0.00218 |
| AdamW | RMSNorm + sink | 0.53508 | 0.54996 | −0.00189 | −0.00090 |
| Muon + AdamW | RMSNorm | 0.49050 | 0.50717 | — | — |
| Muon + AdamW | TanhNorm | 0.63623 | 0.68347 | +0.17630 | +0.03056 |
| Muon + AdamW | Derf | 0.66135 | 0.72272 | +0.21555 | +0.04470 |
| Muon + AdamW | DyT | 0.67171 | 0.72921 | +0.22204 | +0.04083 |
| Muon + AdamW | RMSNorm + sink | 0.48861 | 0.51429 | +0.00712 | +0.00902 |

The penalty is NVFP4 loss minus MXFP8 loss under the same architecture. For example, AdamW with TanhNorm slightly favored NVFP4, yet both models performed worse than the RMSNorm controls. These comparisons keep the same learning rate and initialization recipe for all interventions. They do not measure the best performance obtainable after retuning each architecture.

[Protocol](protocol.md) · [Seed 741 summary](summary.csv) · [Native and common readouts](curves.csv) · [Timings, clipping and memory](updates.csv)

## Sink follow-up with three seeds

With both optimizers fixed, the sink widened the average NVFP4 penalty. AdamW's small mean improvement in NVFP4 loss was smaller than the corresponding MXFP8 improvement. Muon plus AdamW had higher NVFP4 loss with the sink on each seed. Keep the no-sink control.

| Optimizer | NVFP4 loss, baseline → sink | MXFP8 loss, baseline → sink | Change in penalty | Seeds with lower NVFP4 loss |
|---|---:|---:|---:|---:|
| AdamW | 0.54654 → 0.54524 | 0.53253 → 0.52863 | +0.00259 | 2/3 |
| Muon + AdamW | 0.50845 → 0.51420 | 0.49753 → 0.49724 | +0.00603 | 0/3 |

The mean NVFP4 accuracy changes were −0.044 and −0.030 percentage points respectively. The common MXFP8 readout also showed a wider gap, by 0.00335 with AdamW and 0.00819 with Muon. These are three matched seeds, including the first screen. Only the sink was repeated because the three alternative prenorms already showed much higher loss in both formats.

[Three-seed comparison](sink_summary.csv) · [All scores](sink_curves.csv) · [Performance and memory](sink_updates.csv)
