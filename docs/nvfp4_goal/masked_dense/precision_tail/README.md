# When does training precision affect D512 loss?

[Separate forward and backward choices](../directions/README.md) show which part of the D512 training difference persisted through update 1,500.

[Interactive results](index.html) · [Experiment and reproduction](protocol.md) · [Scores](d512_scores.csv) · [Paired results](d512_paired.csv) · [Means](d512_means.csv) · [Equal MXFP8 budgets](d512_budget.csv)

**With Muon plus AdamW, the first 12 updates in MXFP8 recovered 33% of the mean training gap on the larger validation window.** The last 12 recovered 4% when evaluated the same way. The early gain varied by seed and validation window. Keeping the original training and switching only the evaluator explains most of the apparent benefit of finishing in MXFP8.

These results cover the six-layer [18.2M bidirectional encoder](../README.md) with fixed RMS prenorm, QK RMSNorm and BF16 attention. Only QKV, O and the two SiTU projections switch precision, in both directions of training. Within a seed each run sees identical inputs, masks and learning rates for 1,500 updates. A switch preserves the model and optimizer state. We tested both directions after updates 12, 93, 372, 1,128, 1,407 and 1,488. The 72 switched endpoints and 12 uninterrupted controls each have two evaluation formats and two validation windows. Both runs of the controls matched the archived training histories and native validation checkpoints.

## Uninterrupted controls

Three-seed mean cross-entropy in nats per masked byte. The larger window contains 157,696 hidden targets, disjoint from training and the original 19,712 targets on the same shard. The middle loss column uses the NVFP4-trained model in the MXFP8 evaluation graph. The training difference compares the first two columns. The evaluation difference compares the last two with weights held fixed.

| Window | Optimizer | MXFP8 | NVFP4 evaluated in MXFP8 | NVFP4 | Training Δ | Evaluation Δ |
|---|---|---:|---:|---:|---:|---:|
| Larger | AdamW | 0.48164 | 0.48539 | 0.48820 | +0.00375 | +0.00282 |
| Larger | Muon + AdamW | 0.43686 | 0.44559 | 0.45065 | +0.00873 | +0.00506 |
| Original | AdamW | 0.55204 | 0.55553 | 0.55876 | +0.00349 | +0.00323 |
| Original | Muon + AdamW | 0.50773 | 0.51717 | 0.52077 | +0.00944 | +0.00360 |

## Equal numbers of MXFP8 updates

Each row spends the indicated updates in MXFP8 and the rest in NVFP4. Entries are differences from uninterrupted NVFP4 training, with **every model evaluated in MXFP8** on the larger window. Negative means lower loss. The last column counts seeds where starting in MXFP8 beat uninterrupted NVFP4.

| Optimizer | MXFP8 updates | MXFP8 first | MXFP8 last | Early wins |
|---|---:|---:|---:|---:|
| AdamW | 12 | −0.00167 | +0.00074 | 1/3 |
| AdamW | 93 | −0.00185 | +0.00083 | 2/3 |
| AdamW | 372 | −0.00235 | +0.00147 | 2/3 |
| Muon + AdamW | 12 | −0.00286 | −0.00033 | 3/3 |
| Muon + AdamW | 93 | −0.00223 | +0.00205 | 2/3 |
| Muon + AdamW | 372 | −0.00236 | −0.00161 | 2/3 |

For the first 12 MXFP8 updates, Muon loss changes were −0.00504, −0.00274 and −0.00080 on seeds 741–743. The original window had a larger mean improvement of 0.00504 but only one winning seed. AdamW changes on the larger window were −0.01625, +0.00877 and +0.00249. Its mean depends heavily on seed 741.

## Why native evaluation changes the ranking

With Muon on the larger window, uninterrupted NVFP4 scored 0.45065 and 86.279% accuracy. Starting with 12 MXFP8 updates and finishing in NVFP4 gave 0.44842 and 86.364%. Ending with 12 MXFP8 updates and evaluating in MXFP8 looked better at 0.44526 and 86.432%. But simply evaluating the uninterrupted NVFP4 weights in MXFP8 already gave 0.44559. Only 0.00033 of the 0.00539 reduction remained attributable to the different training trajectory under this evaluator.

The early switches were added after inspecting the late switches. The two windows share learned weights and do not increase the number of seeds. This study measures fixed-token loss and accuracy. It leaves hybrid throughput, the contributions of forward versus backward, and transfer to other architectures untested. The [fixed-token gap between NVFP4 and MXFP8](../../masked_penalty.md) remains open.
