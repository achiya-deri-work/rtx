# Packing sparse NVFP4 weights during AdamW

20 December 2026 · [Timing groups, kernel profiles and training metrics](sparse_writeback.json.gz) · [Hybrid control](sparse_outer_training.md) · [SwiGLU study](sparse_swiglu.md)

**Keep forward packing as the default.** Both desktop comparisons favor
writeback by about 1%, inside the 2% timing tolerance. It costs roughly
150 MiB and the 8 GB laptop showed no speedup in sequential training.

## Scope and ownership

Use `--weight-pack writeback` in the static sparse trainer with NVFP4,
`--outer-scales hybrid`, compact or wide execution and separate product
packing. This study used compact moments. The model has 302,625,040
parameters, eight D768 layers, 60 H256 experts, top four, MXFP8 attention
and 15 × 512 input bytes per update. The original BF16 model tensors feed
MXFP8 backward. FP32 masters, clipping and moment arithmetic stay unchanged.

For each group of four AdamW lanes, the writer rounds the updated values
to BF16 and computes one E4M3 scale across 16 weights. It writes packed
E2M1 values and swizzled scales directly into persistent buffers. Forward
packs only activations for both grouped GEMMs. This removes a logical
540 MiB of BF16 reads per step. The packed bank holds 135 MiB of data
and 16.875 MiB of block scales. It replaces 4.219 MiB of weight peaks.
The allocator also accounts for changes in temporary storage.

The writer uses a fixed power-of-two weight factor of 1/1024, chosen
from the [earlier range replay](sparse_outer_scale.md). A nonzero
16-value block maximum must lie in [0.000091552734375, 2.625].
A sticky device flag records out-of-range or nonfinite blocks. Initialization
and validation check it and fail on violations. There is no per-step host
sync or automatic recovery, so a bad update can affect subsequent steps
before validation. Keep this policy specific to the studied models.
The RMSNorm input bound and current SwiGLU product scaling remain unchanged.

The packed tensors are nonpersistent model buffers. The trainer fills
them before the first forward, then rewrites them in place in the update
graph. The evaluator rebuilds them after loading the BF16 parameters.
Changing weights outside this update requires refreshing derived state
before reuse. Use a fresh model when changing packing policy.

## Paired step timing

Torch 2.15.0+cu132 and CuTe DSL 4.9. The trained seed 841 step-12,000
checkpoint was replayed with zero learning rate. Both CUDA graphs,
including clipping, optimizer and writeback, were timed with resident
inputs after compilation and warmup. Each arm has 16 samples averaging
10 steps each. Four groups used ABBABAAB / BAABABBA / BAABABBA / ABBABAAB
with four-second gaps. GPU 1 reversed the assignments. Speedups use the
median of group ratios. Latency percentiles describe sample means in ms.

| RTX 5090 | Packing | Median | p95 | p99 | Paired speedup |
|---|---|---:|---:|---:|---:|
| GPU 0 | Forward | 22.286 | 22.290 | 22.292 | 1× |
| GPU 0 | Writeback | 22.071 | 22.081 | 22.089 | 1.0098× |
| GPU 1 | Forward | 21.901 | 22.393 | 22.426 | 1× |
| GPU 1 | Writeback | 21.637 | 21.772 | 22.071 | 1.0124× |

All eight groups favored writeback. The loss matched exactly on all
eight check windows on each GPU. Median relative gradient L2 differences
were 0.687% and 0.737%. Repeating a single graph gave 0.705–0.734%.
A separate comparison on the same checkpoint found zero changed packed
bytes or effective scales across all 283,115,520 expert weights.
The FP32 outer and E4M3 block factors can differ individually.

### Where the time went

Nsight Systems on GPU 0, mean summed kernel time per step over five
replays in separate processes. The two most affected categories are
the NVFP4 quantizers and the expert update. The remaining quantizers
pack the normalized input and gated product. Kernel times include
profiler effects and exclude launch gaps.

| Named kernel group | Forward packing (ms) | Writeback packing (ms) |
|---|---:|---:|
| NVFP4 quantization | 0.530 | 0.127 |
| Expert AdamW | 3.728 | 3.847 |
| NVFP4 grouped GEMMs | 0.333 | 0.352 |
| Native routing kernels with routing_ in their name | 2.483 | 2.478 |
| All kernels | 21.579 | 21.306 |

The archive includes short kernel names, launches per step and ms per
step. The isolated replay allocation peak rose by 153.5 MiB. The mean
post-warmup peak during training rose by 152.1 MiB.

## Learning checks

Three fresh writeback runs used the [previous three hybrid controls](sparse_swiglu.md).
We verified identical initialization, schedules, training streams including
masks, validation sets and holdout streams within each pair. Each model
trained for 2,048 updates. The independent holdout has 32,351 masked
targets from 420 documents. Lower bits per masked target are better.

| Seed | Validation forward | Validation writeback | Holdout forward | Holdout writeback |
|---|---:|---:|---:|---:|
| 841 | 1.34926 | 1.35089 | 1.05344 | 1.06168 |
| 842 | 1.34857 | 1.34226 | 1.06983 | 1.07274 |
| 843 | 1.36341 | 1.35403 | 1.07842 | 1.07615 |
| Mean | 1.35375 | 1.34906 | 1.06723 | 1.07019 |

With common BF16 expert evaluation, mean holdout bits were 1.06802 and
1.06931 respectively. All runs completed without recorded range violations.
The mixed results and short horizon do not establish convergence equivalence.

### RTX 5070 Laptop

One 256-step run per policy used the [laptop recipe](sparse_laptop.md),
seed 841 and identical input and mask streams. Both completed with zero
allocation retries or scale violations. Each row summarizes 12 windows
of 16 training steps after the first 64. These are sequential training
measurements, with forward packing first. Thermal and order effects
may contribute. The peak includes startup and graph capture.

| Packing | k tokens/s | p50 / p95 / p99 ms | Peak allocated / reserved GiB | CUDA free after capture MiB | Validation bits |
|---|---:|---:|---:|---:|---:|
| Forward | 85.61 | 89.71 / 94.26 / 95.46 | 4.61 / 5.66 | 1245 | 2.41412 |
| Writeback | 82.77 | 92.80 / 95.64 / 95.75 | 4.75 / 5.88 | 1081 | 2.42603 |

## Reproduction

Use the full FineWeb study corpus and the trained checkpoint for timing.
For the reversed pair, swap the two weight packing modes. For training,
set an empty RUN directory for each seed and mode and follow the same
evaluation procedure as the hybrid control.

```bash
export CUTE_DSL_USE_EXTENSION_COMPILER=1 TORCHINDUCTOR_COMPILE_THREADS=1
python -m benchmarks.check_sparse_writeback "$CHECKPOINT" weights.json
python -m benchmarks.sparse_speed --checkpoint "$CHECKPOINT" \
  --arms compact compact --attention mxfp8 --outer-scales hybrid hybrid \
  --weight-pack forward writeback --check-replays --repeats 10 --output pair.json
for mode in forward writeback
do
  nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$mode" \
    python -m benchmarks.profile_sparse_writeback --checkpoint "$CHECKPOINT" \
    --weight-pack "$mode" --output "${mode}_mem.json"
done
python -m benchmarks.train_sparse_mlm "$RUN" swiglu --attention mxfp8 \
  --execution compact --outer-scales hybrid --weight-pack writeback \
  --steps 2048 --seed "$SEED" --log-every 64 --eval-every 512 \
  --val-batches 32 --save-every 2048
python -m benchmarks.eval_sparse_mlm "$RUN" --arm swiglu
```
