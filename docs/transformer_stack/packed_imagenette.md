# Packed ViT training on Imagenette

18 December 2026 · RTX 5090 · Torch 2.14.1+cu132 · RTX `c95ea39` · [Measurements](packed_imagenette.json.gz)

The [RMSNorm and saved MXFP8 SwiGLU study](packed_imagenette_rms.md)
uses fresh initialization and compiled training throughout. This page
retains the original LayerNorm and GELU experiment.

## Compiled training step

The [compiled benchmark](../../benchmarks/compiled_packed_imagenette.py)
replays a training step from the FA4 seed 913 final checkpoint.
The [compiled measurements](packed_imagenette_compiled.json.gz) include
timing groups, correctness checks, compiler options and kernel times.

| Packed images | FA4 ms P50 / P95 / P99 | RTX ms P50 / P95 / P99 | Speedup |
|---|---:|---:|---:|
| Mixed | 14.76 / 14.97 / 14.99 | 13.06 / 13.36 / 13.39 | 1.130× |
| One 4,096-token image | 15.16 / 15.41 / 15.42 | 13.48 / 13.82 / 13.83 | 1.127× |
| Resized | 12.15 / 12.38 / 12.46 | 11.20 / 11.49 / 11.52 | 1.086× |

We followed G2DETR's BF16 feature and weight placement, FP32 residual
addition, FP32 norm statistics and affine math, and FP32 optimizer masters.
The model and loss use static fullgraph Inductor, max autotuning, TF32 and
`emulate_precision_casts=True`. A single outer CUDA graph per arm captures
the compiled forward and backward plus clipping, AdamW and weight refresh.
Inductor's own graph capture is disabled. We preserved this ViT's BF16
projections, GELU MLP and FP32 pooling and head. The detector uses MXFP8
internal projections and SwiGLU. The two models have different architectures.

The timing boundary includes GPU image staging and augmentation. Before
each sample we restored the checkpoint's model and optimizer state. Both
arms used the same GPU within each pair (GPU 1 for mixed and outlier,
GPU 0 for resized), with the four interleaved groups described below.
All 12 groups favored RTX. Some individual samples varied by over 2%.
Across both arms and all packs, compiled versus eager at the same BF16
boundaries gave at most 0.19% logit relative L2 and gradient cosine above
0.99998. These checks cover single steps. The eight training runs below
used their original FP32 residual stream.

### Compiled RTX kernel accounting

| Pack | GEMMs outside attention core | Attention forward + backward | Combined share of update | Combined share of model |
|---|---:|---:|---:|---:|
| Mixed | 54.12% | 26.20% | 80.32% | 86.84% |
| Outlier | 51.95% | 27.52% | 79.47% | 87.12% |
| Resized | 58.10% | 18.94% | 77.04% | 85.08% |

Separate Nsight Systems captures measured one step per pack and arm.
The model interval runs from patch projection through its weight gradient,
including loss. The update also includes image staging and the optimizer.
The first two columns divide by the entire update. We count CUTLASS,
Triton matrix products, other GEMM kernels and the fused projection gradient
once each, then add the two main attention kernels. Kernel durations include
loads, stores, softmax and other fused operations. They cannot measure
tensor-core utilization. We verified there was no kernel overlap.

On mixed grids, Inductor fused residual adds and casts with LayerNorm in
forward and backward. Non-GEMM kernels containing LayerNorm totaled 0.52 ms
of the 13.36 ms traced step. The separate eager launches below overstate
the opportunity for new fusion kernels in compiled training.

## Training

We trained a 15,846,202-parameter classifier from scratch on
[Imagenette 320](https://github.com/fastai/imagenette), a ten-class subset of
ImageNet. This pilot measures the effect of changing the attention backend
on a small encoder. Full ImageNet-1K training remains untested.

| Seed | FA4 top-1 | RTX top-1 | Change in points | RTX checkpoint on FA4 | FA4 / RTX validation NLL |
|---|---:|---:|---:|---:|---:|
| 913 | 75.31% | 74.47% | -0.84 | 74.50% | 0.8001 / 0.8164 |
| 914 | 73.78% | 73.91% | +0.13 | 73.94% | 0.8419 / 0.8380 |
| 915 | 75.31% | 75.16% | -0.15 | 75.11% | 0.8008 / 0.7951 |
| 916 | 74.29% | 74.27% | -0.03 | 74.32% | 0.8354 / 0.8215 |
| Mean | 74.68% | 74.45% | -0.22 | 74.46% | 0.8196 / 0.8178 |

Native top-1 and cross-entropy use each model's training backend. The common
evaluation runs both checkpoints with BF16 FA4 to separate training drift
from the effect of switching arithmetic at evaluation.
Changes use unrounded scores. The mean native difference was −0.22 points
with a paired standard deviation of 0.43 points. Three seeds finished
within 0.16 points. Four pairs leave uncertainty about small accuracy
changes, though all eight runs completed with finite gradients and optimizer
states. The speed benefit held across all three measured packs.

* Each run saw eight epochs of 591 steps with 16 images and 16,384 real
  patches per step. Training shuffled 9,469 images and dropped the final
  13 each epoch. Validation scored all 3,925 examples once per evaluation,
  using the same deterministic image sizes throughout.
* The source images were center-fitted to 320 pixels. Training randomized
  crop, flip, brightness and assignment to 16 layouts. Four families cover
  mixed grids, similar rectangles, 1,023/1,025-token tails and an outlier.
  Patch size eight gives 256–4,096 tokens per image. The largest view
  upsamples to 512 pixels. This simulates geometry variation with a finite
  layout bank, without introducing new high-resolution detail.
* Six pre-LayerNorm blocks have width 512, bidirectional MHA with eight
  64-wide heads, per-image 2D RoPE, Q/K RMSNorm, trainable query gains
  and a 1,536-wide GELU MLP. We mean-pool patches per image. Both paths
  use combined BF16 QKV projections, BF16 output projections and MLPs,
  FP32 residuals, norms, classifier and master weights. RTX uses
  `MXFP8AttentionConfig(qkv_projection="combined")`, including saved
  MXFP8 Q/K and BF16 attention output. FA4 uses the dense RTX prologue.
  Neither arm searches configurations during the run.
* AdamW uses betas 0.9/0.95, decay 0.05 on matrices, global gradient
  clipping at 1, label smoothing 0.1, 472 warmup steps to 0.00035 and
  cosine decay to 10% of that rate. Within each seed we checked hashes
  of starting weights, pixels, indices, layout selections and augmentations
  through every epoch. Seeds 913–914 ran FA4 on GPU 0 and MXFP8 on GPU 1.
  Seeds 915–916 reversed the assignment.
* Two preliminary runs failed with CUDA error 719 after epoch two. We
  discarded both and restarted from initialization with one retained
  training graph and one retained validation graph per run. The precise
  cause of the earlier launch failure remains unknown.

## Historical eager CUDA graph measurements

| 16-image pack | Tokens | FA4 ms P50 / P95 / P99 | RTX ms P50 / P95 / P99 | Speedup |
|---|---:|---:|---:|---:|
| Mixed grids | 16,384 | 17.36 / 17.62 / 17.62 | 15.67 / 15.93 / 15.94 | 1.109× |
| One 4,096-token image | 16,384 | 17.81 / 18.13 / 18.14 | 16.10 / 16.46 / 16.49 | 1.106× |
| Resized rectangles | 14,176 | 13.88 / 14.08 / 14.22 | 12.87 / 13.06 / 13.06 | 1.081× |

Both paths ran on the same 5090. Before each sample we restored weights
and AdamW state from the FA4 seed 913 final checkpoint outside the timer.
We timed image selection and augmentation from decoded GPU-resident pixels,
staging the packed batch, forward, loss, backward, clipping and AdamW.
Disk reads, JPEG decode, compilation, graph capture and validation are
excluded. The rectangles use Imagenette pixels with a V3Det shape pattern.
The maximum sequence bound stays at 4,096 throughout.

After five warmups per arm we took 16 CUDA event samples per arm and
pack, in groups `ABBABAAB BAABABBA BAABABBA ABBABAAB` four seconds apart.
Speedup is the inverse median of group median latency ratios B/A.
Every group favored RTX. Individual RTX outlier-pack and FA4 rectangle
samples exceeded 2% deviation from their medians. With 16 observations
the tail percentiles mostly describe the slowest sample.

### Eager kernel accounting

Separate Nsight Systems traces on GPU 0 captured one step per backend and
pack. These are kernel sums in milliseconds. The two attention columns
cover the main forward and backward kernels only. Auxiliary work, QKV
and output projections are outside these columns.

| Pack | FA4 forward / backward | RTX forward / backward | RTX CUTLASS GEMMs | RTX step range |
|---|---:|---:|---:|---:|
| Mixed | 1.45 / 3.56 | 0.75 / 2.98 | 7.79 | 16.54 |
| Outlier | 1.55 / 3.84 | 0.84 / 3.27 | 7.83 | 16.92 |
| Resized | 0.82 / 2.09 | 0.51 / 1.72 | 6.69 | 13.61 |

The CUTLASS column counts only `Kernel2` launches. All kernel durations
include their own loads, stores, stalls and fused operations. The following
shares use the entire traced RTX step as the denominator. The GEMM column
adds the fused output-projection gradient (`_projection_dgrad`) and small
GEMMs with `gemm` in the kernel name to the CUTLASS time above.

| Pack | GEMM kernels outside attention core | Fused attention forward + backward | Combined |
|---|---:|---:|---:|
| Mixed | 48.94% | 22.56% | 71.50% |
| Outlier | 48.07% | 24.30% | 72.37% |
| Resized | 51.12% | 16.36% | 67.49% |

The combined column includes the matrix products inside attention along
with softmax, reductions and other fused work. These durations cannot
isolate tensor-core activity. The RTX kernels did not overlap in these
three ranges. Separate copies, casts and packing are charged to the step
outside these columns. On mixed grids, LayerNorm kernels took 1.34 ms,
FP32 adds 0.81 ms, elementwise copies and casts 0.62 ms, and GELU 0.47 ms.
Explicit CUDA memcpy operations took another 0.012 ms. The resized pack
has less attention work per token, which reduces the benefit of faster
attention. Within attention, backward has the largest remaining cost.

## Numerical checks

At two final checkpoints (FA4 seed 913 and RTX seed 914), each probe
compared both paths at identical weights on the same augmented images.
Errors are median relative L2 against FA4. Updates include clipping,
the checkpoint's optimizer moments and actual FP32 parameter rounding.

| Quantity | Comparisons | Whole model | Attention | Query log-gains |
|---|---:|---:|---:|---:|
| Gradients, 16 images | 32 | 1.98% | 2.83% | 2.83% |
| AdamW update, 16 images | 8 | 1.12% | 1.26% | 1.55% |
| AdamW update, 128 images | 4 | 1.02% | 1.20% | 1.37% |

The 128-image check averaged eight gradients before clipping. The small
sample does not establish a batch-size trend. Median whole-model gradient
cosine was 0.99981, with a worst relative L2 error of 5.45%.

For varying image counts, [copy_pack_](../../benchmarks/probe_packed_imagenette.py)
updates positions, offsets, pooling and labels in place. It repeats the
last offset in unused slots, zeros unused pooling rows and sets unused
labels to the loss ignore index. One 32-slot MXFP8 graph replayed
32 → 16 → 8 → 32 real validation images at 16,384 tokens. Versus exact-size
eager MXFP8, maximum relative L2 was 1.09e-7 on logits and 0.603% on any
individual parameter gradient. This is a separate replay check. The
learning runs always used 16 images per update.

## Reproduce

Use the RTX environment with NumPy, Pillow and the prerequisites for the
FA4 comparison. Set `FA4` to a clean upstream FlashAttention checkout at
`064643897f27c3d7b2058743d9e4dbdbf0d66325`. The loader checks its CuTe source.
Run from the RTX root with one visible GPU and a fresh work directory.
The image cache takes about 4.1 GB on disk and on the GPU.

```bash
curl -fL https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz -o imagenette2-320.tgz
python -m benchmarks.prepare_packed_imagenette imagenette2-320.tgz data/imagenette
for arm in bf16 mxfp8; do
  python -m benchmarks.train_packed_imagenette --data data/imagenette --fa4-source "$FA4" \
    --arm "$arm" --output runs/imagenette --seeds 913 914 915 916
done
probe=(python -m benchmarks.probe_packed_imagenette --data data/imagenette --fa4-source "$FA4")
for mode in diagnose slots bench; do
  "${probe[@]}" --checkpoint runs/imagenette/bf16-913/final.pt --mode "$mode" --output "$mode.json"
done
"${probe[@]}" --checkpoint runs/imagenette/mxfp8-914/final.pt --mode diagnose --output diagnose-mx.json
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi \
  --capture-range-end=repeat:3 --cuda-graph-trace=node -o vittrace \
  "${probe[@]}" --checkpoint runs/imagenette/bf16-913/final.pt --mode trace --output trace.json
compiled=(python -m benchmarks.compiled_packed_imagenette --data data/imagenette --fa4-source "$FA4"
          --checkpoint runs/imagenette/bf16-913/final.pt)
for pack in standard resized; do
  "${compiled[@]}" --pack "$pack" --output "$pack.json"
  nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=repeat --cuda-graph-trace=node -o "compiled-$pack" \
    "${compiled[@]}" --pack "$pack" --trace --output "$pack-trace.json"
done
```

The compressed record contains the exact training script, per-epoch
metrics and hashes, matched-pair audits, probes, timings and trace summaries.
The current script generalizes the layout helper to different image counts.
The per-epoch allocator counters use a baseline before training capture and
exclude already-resident allocations. Use the [graph pool study](attention_scratch.md)
for memory comparisons.
