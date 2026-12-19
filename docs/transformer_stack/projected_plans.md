# Portable projected attention plans

19 December 2026 · based on RTX `9ecfce2` · Torch 2.14.1+cu132 · two RTX 5090s

[Usage and compatibility](../attention_autotuning/plans.md#share-a-plan-between-the-function-and-module) · [Driver](../../benchmarks/review_training_paths.py) · [Calibration trials and independent replay timings](projected_plans.json.gz)

**For users who own projection weights**, `tune_mxfp8_attention` can
calibrate the whole attention sublayer once. The explicit function and
module accept the same immutable plan. In these tests the compiled
search found wins for causal GQA and image cross-attention. The two
bidirectional image self-attention packs were within 1.2% of default
on held-out lengths. Keep the default for those packs unless repeated
use on the target model justifies calibration.

## Does compiling the search matter?

Each comparison uses the same compiled forward and backward boundary on
both sides. A uses the original MXFP8 schedule with separate projections.
B uses a plan selected on two other packs. Only the search changes between
eager and Inductor calibration. Both searches use the quick eight-trial
limit with a 90-second soft budget. Setup times include search and any
compiler work on that machine with its existing kernel caches.

| Held-out pack | Search | Selected plan | Setup s | A → B ms | Paired speedup | Peak change MiB |
|---|---|---|---:|---:|---:|---:|
| Images MHA64 | Eager | Combined QKV | 3.3 | 1.158 → 1.150 | 1.007× | −0.5 |
| Images MHA64 | Inductor | Default | 16.2 | 1.175 → 1.170 | Same plan | 0 |
| Image cross-attention MHA64 | Eager | Default | 1.5 | 0.521 → 0.522 | Same plan | 0 |
| Image cross-attention MHA64 | Inductor | Combined KV and changed traversal | 18.8 | 0.522 → 0.512 | 1.025× | −10.8 |
| Causal text GQA128 | Eager | Combined QKV and long queries first | 4.1 | 2.446 → 2.385 | 1.026× | +36.0 |
| Causal text GQA128 | Inductor | Combined QKV and long queries first | 14.2 | 2.442 → 2.383 | 1.026× | +36.0 |
| Images with empty slots MHA64 | Inductor | Single sequence per group | 17.9 | 1.257 → 1.241 | 1.012× | 0 |
| Causal text GQA64 | Inductor | Combined QKV and long queries first | 22.3 | 1.044 → 1.013 | 1.030× | +16.8 |

The two same-plan controls varied by up to 0.9% on the paired estimator.
Peak change is B minus A in incremental allocated bytes during capture and
first replay. Projection layout can change tensor lifetimes independently
of the opt-in budget for partial KV or decoded O scratch.

* **Images.** Eager calibration estimated 1.026× for combining projections.
  Compiled calibration found 1.004× and 1.006× on its two packs and kept
  the original schedule. On the second image profile, single-sequence
  grouping cleared the calibration gates but saved only 1.2% on the unseen
  pack. The timing margin applies to the calibration distribution.
* **Cross-attention.** Combining KV and changing backward traversal was
  the only candidate to clear the compiled gates. The four held-out
  timing groups ranged from 1.019× to 1.041×. Eager calibration had
  measured a small regression for that candidate.
* **Causal GQA.** Combined projections alone and long queries first alone
  both missed the compiled promotion gates on both widths. The combination
  passed. GQA64 allowed 48 MiB of extra scratch, enough to test separate
  FP32 KV partials at full bucket capacity. That candidate measured
  0.985× and 0.981× during calibration. The default scratch allowance stays
  zero.

All selected plans preserved the square-scaled recipe, FP32 dQ and output
state. The maximum relative L2 difference over outputs and all requested
gradients on held-out packs was 0.411% against the default MXFP8 path.
The comparison measures scheduling effects. It does not establish
BF16 accuracy or training convergence.

## Method

Inputs were synthetic with seed 7319. Images used 16 slots totaling
16,384 tokens with a 2,304 bound, or a separate mixed pack with a 2,048
bound and two empty slots. Cross-attention used 16 × 256 queries and
the original image memory. Text used eight slots totaling 16,384 tokens,
a 4,096 bound and 8:2 GQA. MHA used 8:8 heads. The first three profiles
ran on device 1 and the last two on device 0. Each pair used one GPU.

The driver changes the length order and shifts a boundary for calibration.
The mixed profile uses two separate tail-heavy length vectors. Each search
timed the seed and seven alternatives on both examples. The [promotion
rules](../attention_autotuning/plans.md#selection-and-cost) require
numerical validation and consistent weighted savings. Inductor calibration
used the same static fullgraph options as the holdout. Each measurement
includes the four projections, Q/K RMSNorm, RoPE, gain, attention, all
input and parameter gradients and any required staging. It excludes MLP,
optimizer, data loading and search.

Holdout timings use warmed CUDA graphs with 16 samples per arm across
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB`, separated by four seconds.
Speedup is the reciprocal of the median of group B/A latency ratios.
The archive includes p50, p95 and p99, kernel profiles, measured timing variation, per-tensor errors, calibration packs
and trial-level evidence. Tail estimates from 16 samples are descriptive.
A separate process reloaded the three device 1 Inductor winners with
search disabled and verified finite gradients.

## Reproduce

Use fresh output directories for a cold winner lookup. Existing compiler
caches can reduce setup time.

```bash
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.review_training_paths --output /tmp/rtx-eager-plans \
  portable-images portable-text portable-cross
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.review_training_paths --output /tmp/rtx-compiled-plans \
  calibrated-images calibrated-text calibrated-cross
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.review_training_paths --output /tmp/rtx-extra-plans \
  calibrated-mixed calibrated-text64
```
