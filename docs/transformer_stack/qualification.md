# Wider MXFP8 attention and packed training

19 December 2026 · SM120 · CuTe DSL 4.7.0 · [Measurements and trial records](qualification.json.gz)

These checks cover the [new head layouts](cute_packed.md), [projected
attention](projected_cute.md) and saved MXFP8 SwiGLU. The archive
includes source hashes, individual paired attention times, calibration
trials, 200-step training windows, sampled update norms, validation
metrics and input hashes. The benchmark scripts run from a checkout.

## Packed forward and backward

| Workload | Heads Q:KV | D | RTX 5090 | RTX ms | × FA2 | × FA4 | × default |
|---|---:|---:|---|---:|---:|---:|---:|
| Bidi 16 × 512 | 4:4 | 64 | TUF | 0.073 | 1.480 | 1.420 | = |
| Bidi images | 12:12 | 64 | TUF | 0.581 | 1.444 | 1.356 | = |
| Bidi 16 × 1,024 | 16:16 | 64 | TUF | 0.968 | 1.321 | 1.285 | = |
| Bidi images | 24:24 | 64 | Astral | 1.166 | 1.338 | 1.258 | = |
| Bidi cross | 12:12 | 64 | TUF | 0.306 | 1.522 | 1.228 | 1.031 |
| Causal 4 × 2,048 | 16:4 | 128 | Astral | 0.890 | 1.628 | 1.724 | 1.098 |
| Causal 2 × 4,096 | 32:8 | 128 | Astral | 2.903 | 1.699 | 1.725 | 1.052 |

RTX ms is the median in the FA2 pairing. Each ratio uses the median
within-group latency ratio, with values above one favoring the quick
MXFP8 plan. An equals sign indicates identical schedules. All calls
start with BF16 Q, K and V after projection. RTX includes quantization,
the attention forward pass and dQ/dK/dV. The references are Torch
2.14.1+cu132 native Flash varlen and upstream FA4 at
`064643897f27c3d7b2058743d9e4dbdbf0d66325`. Both run in BF16.
These timings exclude projections, tuning and optimizer work.

The image pack repeats the lengths 196, 256, 400, 576, 784, 1024,
1296 and 1600 twice. The cross pack has eight aligned pairs totaling
2,944 Q and 16,192 KV tokens. For variable lengths, calibration changes the slot
order and measurement uses the original order. The distribution of
lengths stays fixed. Uniform rows have the same shape at calibration
and measurement. Each pair used a single card and CUDA graph replay
in four groups of `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB`,
four seconds apart. There are 16 observations per arm. The archived
p95 and p99 are descriptive.

Against an independent dense FP32 reference, the worst relative L2
errors across the seven RTX rows were 5.39% for O, 6.81% for dQ,
6.73% for dK and 5.52% for dV. These are quantization differences
on random inputs. The comparison between schedules uses the much
tighter 0.5% limit against the same MXFP8 arithmetic.

## Quick tuning and memory

The 16:4 GQA search exposed two issues. The original refinement
counted a Triton control that wider layouts omit. A grouped backward
winner could then lead the search to request a nonexistent two-axis
variant. Refinement now uses the actual opening seeds and registered
neighbors. The first successful 12-trial search found a grouped
backward kernel 1.098× as fast as the original quick winner. The
quick search now tries that schedule before its two-miss stop when
the grouping is legal. It still checks outputs and all gradients.
With the new order, quick tuning matched refinement on both 12-head
images and 16:4 GQA. It beat default dispatch by 9.8% on 16:4 and
5.2% on 32:8. On the asymmetric pack the two search budgets picked
different schedules within 1% of each other. The default quick search
has eight slots and two calls per sample. The longer search had 12
slots, three calls per sample and a 90 s soft limit.

The 12-head images and both GQA rows were repeated after the tuning
changes. The other rows retain the earlier paired timings of the same
kernel schedules. The earlier data include the pre-fix GQA search.
Compiler objects could be warm even when the plan directory was empty.
The paired measurements exclude first-use setup time.

On the 8 GB laptops a separate 12-trial 16:4 D128 refinement with
Q/K/V split from one projection stalled under memory pressure. On
the 5070, PyTorch reported a peak of 432 MiB allocated while reserved
memory grew from 918 MiB after the first challenger to 7,574 MiB
after the ninth. Creating fresh streams and private graph pools for
each comparison let reserved memory grow even as live tensors were
released. Reusing only the stream still reached 5,606 MiB after
11 challengers on the 5060.

The search now owns one stream with separate graph pools for the
baseline and challenger. The retiring graph stays alive through its
replacement's capture. It never replays after the replacement takes
ownership. The tuner leaves the application's allocator cache intact.
After the fix, the 5060 Laptop held at 918 MiB reserved after each
of the 11 challengers on both Torch 2.14.1 and 2.15.0. Each ran the
winner again from cache with finite outputs and gradients. Reserved
memory reached 1,148 MiB after the separate gradient check. These
are PyTorch allocator measurements, excluding the driver and display.

## Matched training

| Task | Parameters | Updates per model | BF16 ms | RTX ms | Paired speedup | Extra peak MiB, BF16 → RTX |
|---|---:|---:|---:|---:|---:|---:|
| Imagenette | 35.6M | 20,523 | 32.00 | 25.21 | 1.251× | 2823 → 1413 |
| FineWeb-Edu | 143.2M | 14,315 | 46.67 | 36.35 | 1.284× | 2612 → 1417 |

| Held-out task | Targets | BF16 trained, BF16 eval | RTX trained, BF16 eval | RTX trained, native eval |
|---|---:|---:|---:|---:|
| Imagenette | 3,925 | 0.67976 / 81.580% | 0.67829 / 81.401% | 0.67793 / 81.478% |
| FineWeb-Edu | 196,472 | 1.01914 / 69.160% | 1.01818 / 69.188% | 1.01882 / 69.191% |

The timing table shows median milliseconds for each arm and the
median of the per-batch BF16/RTX ratios. The latter can differ from
the ratio of the two medians. The validation table gives mean
cross-entropy in nats and top-1 accuracy. Scoring
both sets of weights with the same BF16 operators separates training
effects from the change in inference arithmetic. Each pair trained
for 20 minutes total after compilation, alternating which model ran
first on each identical minibatch. Step times include forward, backward,
gradient clipping, fused AdamW and clearing gradients. They exclude
batch preparation, metric sampling and the first ten updates. Extra
peak is the largest increase in allocated CUDA memory above the live
state immediately before a step. Both models and optimizers were
resident, so this measures transient allocations.

Over the last 500 updates, mean loss was 0.6335 vs
0.6290 for the encoder and 0.9926 vs 0.9917 for the decoder
(BF16 then RTX). All step losses and unclipped gradient norms were
finite. Update norms sampled at steps 1, 10 and every 200 steps were
finite. Dynamo recorded two unique graphs after warmup and two at the
end of each pair. This checks one initialization per task with a short
schedule. It cannot establish statistical equivalence across seeds.

* The TUF encoder used 12 D64 heads, width 768 and six blocks.
  Each batch packed 16 augmented Imagenette images into 16,384
  patches across mixed grids, nearly uniform grids and long outliers
  up to 4,096 patches. It trained on 9,469 images with label smoothing
  0.1 and scored all 3,925 validation images without smoothing.
* The Astral decoder used 16 query heads, four KV heads, D128,
  width 2,048 and four blocks with tied embeddings. Each step drew a
  disjoint 8,192-position FineWeb-Edu byte window with individual
  segments bounded at 2,048. Next-symbol targets exclude segment ends.
  Evaluation used 24 held-out windows. The training split excludes
  the document crossing the holdout boundary.
* Both arms used RMSNorm, split-half RoPE, learned per-head query gain,
  combined QKV, BF16 residuals, FP32 master weights and fullgraph
  Inductor with automatic CUDA graphs disabled. Initial weights used
  standard deviation 0.02 truncated at two standard deviations with
  output projections scaled by `1/sqrt(2 × depth)`. Each optimizer
  used betas 0.9 and 0.95, gradient norm clipping at 1, a 300-step
  warmup and cosine decay. The nominal peak learning rates were
  0.00035 and 0.00022.
* The control used native Torch BF16 FlashAttention and a conventional
  SwiGLU with BF16 GEMMs. RTX used normalized projected MXFP8 attention
  with BF16 O and an MXFP8 MLP saving the product in MXFP8. Both
  used fixed dispatch. This comparison changes both operators.

## Regression checks

The CPU suites passed 3,227 tests on Torch 2.14.1 and 3,224 on
Torch 2.15.0. Both used CUDA 13.2 wheels with CUDA hidden. A fresh
import of the packed tuner now initializes CuTe for SM120 before its
first offline compilation. Ordinary `import rtx` stays lazy.
The combined desktop suite passed all 349 tests on each stack,
including gradient checks, plan reloads, operator registration,
fullgraph execution and replay with changing offsets. Each version
ran on one 5090. The Torch 2.15 Astral also held at 918 MiB reserved
across all 11 challengers.

Two concurrent processes shared an initially empty winner directory
and object cache. The same 4,096-token layout used two slot orders,
512/1,536/2,048 and 2,048/512/1,536. The test observed separate
profile entries and a single tuning process per entry. A third
process executed both profiles with zero calls to the timing routine.
Output and input-gradient norms matched across processes.

The 5060 Laptop passed 157 tests on 2.14.1, plus four focused
pool and tuner checks on 2.15.0. Its three exact profile reloads
took 2.23–2.35 ms on 2.14.1. The 5070 Laptop passed 92 tests and
three profile checks on 2.15.0 before the refinement fixes. That
laptop went offline before the final memory test. The 2.15.0 check
on the 5060 used an isolated dependency overlay. Neither laptop
was used to estimate desktop speedups.

The original Torch 2.15 two-worker compilation stall did not recur.
All 27 cross-attention tests passed in 114 s. A second cold run with
fresh Inductor and Triton caches passed both fullgraph replay cases
in 12 s. This leaves the original cause unresolved. The main suites
used one compiler worker. The [residual rounding observation](cute_packed.md#head-coverage)
still applies.

## Reproduce

Use an idle SM120 card and a fresh private output directory. Supply
the pinned FA4 tree, the Imagenette cache created by
[prepare_packed_imagenette.py](../../benchmarks/prepare_packed_imagenette.py)
and a one-dimensional uint16 NumPy byte array with 256 separating
documents. The run used the first two billion positions from the
local FineWeb-Edu cache. The archive records its content hash.
Exact step counts vary with wall time.

```bash
export CUDA_VISIBLE_DEVICES=0 TORCHINDUCTOR_COMPILE_THREADS=1
work=$(mktemp -d)
export RTX_MXFP8_CUTE_CACHE_DIR="$work/objects"
for name in tiny vit large xl cross gqa llm
do
  python -m benchmarks.bench_wide_attention "$name" "$work" --fa4-source "$FA4"
done
python -m benchmarks.train_packed_stack vit "$IMAGENETTE" "$work/encoder"
python -m benchmarks.train_packed_stack lm "$FINEWEB" "$work/decoder"
```
