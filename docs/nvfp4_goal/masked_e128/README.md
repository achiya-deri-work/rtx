# E128 bidirectional training at 32K tokens

[Eight-block follow-up](depth8/README.md) · The 331M encoder reached 1.372× with AdamW and 1.353× with Muon plus AdamW. NVFP4 reduced error at equal training time on all six seed pairs. Muon retained a gap at equal data.

[Attention gradient replay](gradients/README.md) separates temporary V spikes from Muon update direction across three seeds and both optimizers.

[Projection gradient packing](../projection_dy/README.md) improved E128 Muon loss and worsened AdamW loss on all three seeds at similar throughput.

[Frozen inference on the trained checkpoints](inference/README.md) reached 1.144–1.162× packed MXFP8 at 32K. [Loss breakdown](../masked_penalty.md) separates the training and evaluation effects.

[Follow-up on optimizer packing](packing/README.md) compares both weight producers to the same MXFP8 control.

**All 24 paired timing groups cleared 1.30× full-update throughput against MXFP8.** NVFP4 finished 1,500 updates with lower validation loss and higher accuracy in all six comparisons at a matched training clock. At equal updates Muon still favored MXFP8 on all three seeds.

[Interactive results](index.html) · [Protocol and reproduction](protocol.md) · [Summary](summary.csv) · [Seed pairs](seeds.csv) · [Checkpoint scores](curves.csv) · [Timing and memory](updates.csv)

This is a 165.6M-parameter masked-byte encoder with four D768 blocks, a shared H512 SiTU and top four of 128 routed H128 SiTUs. BF16 bidirectional attention, QK RMSNorm, FP32 RoPE, prenorm RMSNorm and the router recipe stay fixed. Sinkhorn works per sample of 512 tokens. The 64 samples share QB and exact repair. MXFP8 and NVFP4 cover QKV, O and both SiTU branches, forward and backward. The NVFP4 optimizer prepares the two routed weight layouts and checks their delayed factors on every replay. No bank required repair in 9,000 NVFP4 updates.

## Complete updates

Medians across seeds 741–743 on the HOME 5090s. Each precision had 16 measured windows per seed, each of 93 consecutive training updates. Phase events record the last replay of a window. Total speed uses paired groups, so it can differ slightly from dividing the displayed medians. Setup, validation and gaps are excluded.

| Optimizer | MXFP8 → NVFP4 ms | Speed | Slowest group | MXFP8 → NVFP4 positions/s | Forward ms | Backward ms | Optimizer ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 37.18 → 27.64 | 1.346× | 1.335× | 879k → 1,183k | 11.76 → 9.20 | 21.68 → 14.83 | 3.71 → 3.63 |
| Muon + AdamW | 39.13 → 29.41 | 1.325× | 1.312× | 837k → 1,111k | 11.89 → 9.17 | 21.14 → 14.24 | 6.07 → 5.95 |

Backward saved about 6.9 ms of the 9.5–9.7 ms gained per step. The optimizer phase includes preparing the next routed weights. Removing that work from forward can change both forward and backward timing. This comparison measures two complete precision recipes. It does not isolate the effect of moving packing to the optimizer or explain the difference from [E32](../masked_e32/isolation/README.md), which also changes width, depth, tokens, expert count and schedules.

Median incremental resident allocation fell from 2,982 to 2,481 MiB with AdamW and from 2,293 to 1,785 MiB with Muon. The incremental peak during setup fell from 7,222 to 5,964 MiB and from 6,533 to 5,265 MiB, respectively. These figures include allocator and graph-pool effects within the paired process. They are unsuitable for estimating standalone peak capacity.

## Same 49,152,000 input positions

Means at 1,500 updates on 78,848 shared hidden validation targets. Each trajectory scored 7,392,000 hidden training targets. Loss is in nats per hidden byte. The common readout temporarily evaluates NVFP4-trained weights in the MXFP8 model. Native scores must repeat after the swap.

| Optimizer | MXFP8 loss | NVFP4 loss | Native Δ | MXFP8 → NVFP4 accuracy | Common loss Δ | Common accuracy Δ |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 0.30617 | 0.30709 | +0.00092 | 90.678% → 90.693% | −0.00081 | +0.066 pp |
| Muon + AdamW | 0.28375 | 0.29153 | +0.00778 | 91.324% → 91.055% | +0.00423 | −0.143 pp |

The native AdamW loss differences were −0.00383, −0.00347 and +0.01007. The seed standard deviation was 0.00792. The small mean difference leaves equivalence unresolved. For Muon, common evaluation recovered roughly 46% of the native penalty. A difference in learned parameters remains. Each optimizer ran on its own board. Compare the precision arms within each optimizer.

## Same training time

The comparison gives MXFP8 its first checkpoint at or beyond the NVFP4 endpoint. The clock counts measured wall time after the first 12 warmup updates. It excludes scoring and compilation. The faster model consumes more data.

| Optimizer | NVFP4 step | MXFP8 step | Extra MXFP8 time | NVFP4 loss Δ | NVFP4 accuracy Δ |
|---|---:|---:|---:|---:|---:|
| AdamW | 1,500 | 1,128 | 0.28–0.41 s | −0.03542 | +1.186 pp |
| Muon + AdamW | 1,500 | 1,221 | 3.15–3.53 s | −0.01260 | +0.406 pp |

All six pairs matched initialization, training and validation data by seed. The report regenerated the corrupted streams from the local TinyStories shard. The experiments use schedules transferred from earlier tuning and cover one data order and a single validation split. These results do not establish the standalone 1.35× phase targets, performance on smaller batches or long-run equivalence.

Raw logs for [AdamW 741](adamw741.json), [742](adamw742.json), [743](adamw743.json) and [Muon 741](muon741.json), [742](muon742.json), [743](muon743.json).
