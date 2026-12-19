# Faster untuned SwiGLU and reliable MLP qualification

19 December 2026 · changes after `9ecfce2` · two RTX 5090s · Torch 2.14.1+cu132

The [training review](training_review.md) found a slow on-chip default and
a fast shared-expert plan rejected after one noisy measurement. This
follow-up covers both fixes. The [measurements](mlp_defaults.json.gz)
include every timing group, per-arm p50/p95/p99, plans, kernel profiles,
memory and numerical checks. See the [MLP guide](../mxfp8_mlp.md) for
eligibility and policy inspection.

## Untuned training

The [new default](../../rtx/_mlp_schedules.py) prepares quantized inputs
and weights once per projection. Aligned BF16 outputs use TMA stores.
Narrow weight-gradient grids get more parallel work by partitioning the
token reduction, subject to panel and workspace limits. The partials and
their tree reduction use FP32. Both arms recompute the gated product.
Both keep the same BF16 model boundary and MXFP8 GEMMs. Neither tunes.

| Tokens × input → hidden → output | Old ms | New ms | Paired gain | Old → new peak MiB |
|---|---:|---:|---:|---:|
| 4,096 × 512 → 1,024 → 512 | 0.916 | 0.219 | 4.18× | 36.0 → 39.1 |
| 16,384 × 512 → 1,024 → 512 | 3.102 | 0.798 | 3.89× | 144.0 → 153.3 |
| 8,192 × 1,024 → 2,048 → 1,024 | 5.642 | 1.232 | 4.58× | 144.0 → 156.4 |
| 16,384 × 512 → 256 → 512 | 1.054 | 0.255 | 4.11× | 56.8 → 56.8 |

GPU 1 measured compiled forward and all gradients against the explicitly
pinned old schedule. Peak is incremental allocation at capture after
warmup. Forward and input gradients matched exactly. Across these cases
the largest weight-gradient relative L2 difference was 0.0140%. Split
reductions change summation order.

GPU 0 compared the same default with compiled BF16 SwiGLU in separate
pairs. Each comparison uses identical parameters, inputs and upstream
gradients. Ratios are local to each pair.

| Tokens × input → hidden | BF16 ms | MXFP8 ms | BF16 / MXFP8 |
|---|---:|---:|---:|
| 4,096 × 512 → 1,024 | 0.236 | 0.230 | 1.039× |
| 16,384 × 512 → 1,024 | 0.850 | 0.836 | 1.017× |
| 8,192 × 1,024 → 2,048 | 1.573 | 1.282 | 1.227× |

Treat the two 512-wide results as near parity given the timing variation.
The wide case gained 1.224–1.229× across groups. The largest relative
L2 against BF16 was 6.70% across outputs and gradients on these random
operands. That compares two different quantization recipes.

### Full Imagenette update

GPU 0 repeated the [six-block mixed batch](training_review.md#the-full-update)
from the seed 913 checkpoint with 16 images and 16,384 tokens. Both arms
used RTX attention, recomputation, identical inputs and restored optimizer
state. Timing includes GPU staging, augmentation, forward, loss, backward,
clipping, AdamW and BF16 weight refresh. It excludes loading and compilation.

| Measure | Old | New |
|---|---:|---:|
| Median update ms | 27.453 | 13.459 |
| p95 / p99 ms | 27.653 / 27.674 | 13.724 / 13.744 |
| Images/s at median | 583 | 1,189 |
| Build peak MiB | 1,425 | 1,385 |
| Loss | 1.1890279 | 1.1890280 |
| Global gradient norm | 3.76262 | 3.76274 |

The paired improvement was **2.040×**. The four group ratios were
2.039–2.044×. Logit relative L2 was 3.82e-8. Each compiled gradient
vector had cosine above 0.99998 against its own eager reference.
This checks one restored update. Convergence remains unmeasured here.
Build peak includes graph construction and has a different baseline
from the per-layer capture numbers.

## Deployment qualification

We reran the packed 16-expert top-4 MoE on GPU 0 with eight trials per
component. A fresh search promoted the shared expert on six clean pairs
with no retries. The complete layer took 1.848 ms versus 5.436 ms with
all tuning disabled. This 2.93× includes router and routed expert tuning.

We then copied the prior cache into an isolated directory. The reader
ignored the old winner whose evidence recorded nonstationary timing.
The journal supplied the exact previously rejected challenger. To exercise
the failure deterministically, we marked only the first challenger timing
as unstable after the actual GPU measurement. This was an injected quality
flag. All times came from the GPU. The next pair used 48 calls per sample
instead of 24 on both arms. The challenger passed all six valid pairs
and both 1% gates. Its median was 0.519 ms versus 1.077 ms for the incumbent.

With the original router and routed expert schedules, the recovered
full layer took 1.820 ms. The [original controlled replay](training_review.md#balancedmoe-and-the-tuning-decision)
held those same schedules fixed and measured 2.733 → 1.807 ms (1.509×)
from changing only this shared plan. The recovery run verifies selection.
Its paired control disabled all tuning.

A fresh process also loaded a saved-product winner. Public inspection
matched all five checked fields including both saved-product flags,
and the complete config round-tripped through JSON.

## Reproduction

Each row uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds
between groups. There are 16 timed observations per arm. Tail estimates
are descriptive. The ratio is the reciprocal of the median across groups
of median B divided by median A. Timing jitter flags remain in the archive.
These results cover SM120 desktop hardware and the listed shapes only.

```bash
python -m benchmarks.review_training_paths --output runs/defaults \
  op-compare_4096_512_1024 op-compare_16384_512_1024 \
  op-compare_8192_1024_2048 op-compare_16384_512_256
python -m benchmarks.review_training_paths --output runs/dense \
  op-implicit_4096_512_1024 op-implicit_16384_512_1024 op-implicit_8192_1024_2048
python -m benchmarks.review_training_paths --output runs/moe moe-images
python -m benchmarks.review_training_paths --output runs/vit \
  --data "$DATA" --checkpoint "$CHECKPOINT" --plan "$PLAN" vit-defaults
python -m pytest -q tests/test_training_review.py tests/test_deployment_qualification.py
```

The classifier uses the [packed SwiGLU study](packed_swiglu.md) inputs.
The tests replay the archived timing decision on CPU and check that the
recovered configuration matches the original challenger.
