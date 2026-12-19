# CuTe packed training calibration on RTX 5090

19 December 2026 · PyTorch 2.14.1+cu132 · CuTe DSL 4.7.0 · tuner changes based on cf8f769

[Usage](plans.md#packed-self-attention-with-your-own-projections) · [Trial times, schedules, errors and confirmations](cute_training.json.gz)

The quick search retained the native schedule for four workloads. On both
causal D64 workloads, forward schedule 19 ran the costliest tiles first.
Separate trials on reordered sequences confirmed the improvement in all four
timing blocks. These timings include attention forward and backward. The
[byte-model runs](../byte_attention/cute20/README.md) used fixed schedules
and include the rest of the model.

| Pack | Heads | Mask | Prologue | First search (s) | Selected vs native in search | Reordered confirmation |
|---|---|---|---|---:|---:|---:|
| Images | MHA64 | Bidi | External | 4.76 | 1.000× | — |
| Mixed | MHA64 | Causal | External | 4.94 | 1.042× | 1.034× |
| 32 × 512 | GQA128 | Causal | External | 4.91 | 1.000× | — |
| 16 × 1024 | MHA128 | Bidi | External | 4.69 | 1.000× | — |
| Images | MHA64 | Bidi | Fused with K gain | 5.64 | 1.000× | — |
| Ragged | GQA64 | Causal | Fused without gain | 6.40 | 1.050× | 1.058× |

The first four rows use the public post-RoPE function. The last two use
the private fused prologue. A 1.000× entry means the native plan was
retained. The first search used an empty winner directory for each case.
Library and compiler caches could be warm. All six winners reloaded in
a fresh process with the timing function disabled. Output and gradient
relative L2 errors versus the matching Triton control were below 0.00034
for the selected schedules.

## Method

Use the [case definitions](../../benchmarks/study_cute_panels.py) with
seed 712 and BF16 views of a joint QKV allocation. Use the lengths twice
and their reverse once as the workload profile. The tuner combines exact
duplicates and weights each pack by frequency. All six searches timed
seven challengers against native CuTe. The ratio in the table divides
weighted native median time by weighted selected median time. Each trial
checks the result and every computed gradient before timing and must
complete every pack. The minimum improvement is 2% overall and more than
1% in each timing block, with at most 3% regression on any single pack.

For confirmation, rotate the original lengths left by three slots, use
seed 839 and build an Example for each selected alternative. Capture
both full training calls after three warmups. Compare eight replays per
observation using ABBABAAB, BAABABBA, BAABABBA and ABBABAAB, separated
by four seconds. The table gives the median of 16 paired ratios in each
confirmation. The confirmation records store cumulative offsets in the
lengths field. The two confirmations test generalization to a different
pack order on this GPU. They do not measure other GPU models.
