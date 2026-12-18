# Packed ViT with RMSNorm and MXFP8 SwiGLU

18 December 2026 · RTX 5090 · Torch 2.14.1+cu132 · RTX `c95ea39` · [Measurements](packed_imagenette_rms.json.gz)

The two arms train a 15,839,546-parameter classifier from scratch on the
same [Imagenette 320](https://github.com/fastai/imagenette) data. Both use
the same saved-MXFP8 SwiGLU implementation, schedule and initialization.
The change within each pair is the attention path, BF16 FA4 or RTX MXFP8.
This ten-class study gives limited evidence about larger datasets.

## Initialization and arithmetic

* Six width-512 blocks use bidirectional attention with eight 64-wide
  heads, Q/K RMSNorm, trainable query gains and per-image 2D RoPE. The
  two pre-norms in each block and the final post-pooling norm use affine
  RMSNorm with epsilon 1e-5 and unit gain. Norm math and affine parameters
  are FP32. Standard PyTorch RMSNorm runs under Inductor.
* Every projection matrix starts with an FP32 draw from a zero-mean normal with
  σ = 0.02 truncated to [−0.04, 0.04]. Only the attention output and
  SwiGLU down matrices receive the additional factor 1/√(2L) with L = 6.
  Their maximum magnitude is 0.011547 before conversion. The measured
  standard deviations after truncation are about 0.01759 for the other
  projections and 0.00508 for the 12 scaled outputs. The classifier bias
  starts at zero.
* The MLP has a 2,048-wide gate/up projection and a 1,024-wide gated
  product. `rtx.MXFP8MLP` uses SiLU and `backward_state="mxfp8"`.
  Backward uses the saved product and scales for the down weight gradient
  and recomputes gate and up for their derivatives. The tuner ran 12
  trials and six paired qualification rounds per token count before
  compilation. Both attention arms reuse the selected plan for all blocks.
* QKV and output projections use BF16. Features stay BF16 between
  blocks. Residual addition, pooling, classifier and AdamW masters use
  FP32. We compile the forward and loss with static fullgraph Inductor,
  max autotuning and precision cast emulation. One outer CUDA graph
  captures the compiled training step, clipping, AdamW and weight refresh.
  Validation replays a separate eager CUDA graph.

The [original recipe](packed_imagenette.md#training) supplies the same
image stream, augmentation, 16-image packs of 16,384 tokens, 256–4,096
patches per image, and optimizer schedule. Because the norm, MLP, precision
and initialization changed together, these runs cannot isolate their
individual effects relative to the earlier classifier.

## Validation

Each run trains for 4,728 updates and evaluates all 3,925 held-out images.
Native top-1 and loss use each training backend. The common evaluation
also scores the RTX-trained checkpoint using BF16 FA4. FA4 used GPU 0 for
seeds 913–914 and GPU 1 for seeds 915–916. RTX used the opposite card.
We checked hashes for initialization, schedule, token layout, images and
augmentation within pairs. Changes in points use unrounded scores.

| Seed | FA4 top-1 | RTX top-1 | Change in points | RTX checkpoint on FA4 | FA4 / RTX validation NLL |
|---|---:|---:|---:|---:|---:|
| 913 | 76.97% | 77.15% | +0.18 | 77.07% | 0.7588 / 0.7507 |
| 914 | 76.87% | 76.51% | -0.36 | 76.61% | 0.7510 / 0.7464 |
| 915 | 77.17% | 78.17% | +0.99 | 78.17% | 0.7340 / 0.7329 |
| 916 | 78.29% | 77.66% | -0.64 | 77.48% | 0.7156 / 0.7369 |
| Mean | 77.32% | 77.37% | +0.04 | 77.33% | 0.7399 / 0.7417 |

The mean paired change was +0.045 points with a standard deviation of 0.72
points across seeds. With FA4 for both evaluations the mean change was
+0.006 points. Four pairs give little resolution for small differences.
All eight runs completed with finite losses, gradients, weights and optimizer
states. We checked every AdamW step counter at each epoch and verified
the final model weights against the rounded FP32 masters.

| Epoch | FA4 mean top-1 | RTX mean top-1 | FA4 mean train loss | RTX mean train loss |
|---|---:|---:|---:|---:|
| 1 | 47.06% | 46.98% | 1.9153 | 1.9182 |
| 2 | 57.79% | 58.83% | 1.5601 | 1.5621 |
| 3 | 66.15% | 65.62% | 1.3827 | 1.3881 |
| 4 | 68.45% | 67.72% | 1.2709 | 1.2734 |
| 5 | 72.32% | 71.62% | 1.1692 | 1.1700 |
| 6 | 74.17% | 74.51% | 1.0798 | 1.0807 |
| 7 | 75.97% | 76.59% | 1.0130 | 1.0138 |
| 8 | 77.32% | 77.37% | 0.9599 | 0.9579 |

## Update time

Both attention backends start each sample from the same FA4 seed 913
checkpoint, optimizer state and input. Restoration is outside the timer.
Each sample includes augmentation from GPU-cached pixels, staging, forward,
loss, backward, clipping, AdamW and weight refresh. JPEG decoding and
compilation are excluded. Each row uses one GPU with 16 samples per arm,
in `ABBABAAB BAABABBA BAABABBA ABBABAAB` order with four-second gaps.
Speedup is the reciprocal median of the four group median ratios RTX/FA4.

| Pack | FA4 ms P50 / P95 / P99 | RTX ms P50 / P95 / P99 | Speedup |
|---|---:|---:|---:|
| Mixed grids | 15.27 / 15.48 / 15.53 | 13.56 / 13.85 / 13.88 | 1.127× |
| One 4,096-token image | 15.65 / 15.86 / 15.90 | 13.90 / 14.23 / 14.25 | 1.126× |
| Resized rectangles | 13.21 / 13.35 / 13.51 | 12.25 / 12.42 / 12.45 | 1.080× |
All 12 timing groups favored RTX. Individual samples varied by over 2%
for RTX on the first two packs and FA4 on the rectangles. Treat P95 and
P99 as descriptive with this sample count. The first two rows used GPU 1
and the last used GPU 0. At the trained checkpoint, the largest relative
logit error between compiled and eager execution of the same backend was
0.151%. The corresponding gradient cosine stayed above 0.99993.

The selected SwiGLU schedules overlap backward work. In separate Nsight
Systems captures, summing kernel durations exceeded the union of active
kernel intervals by 1.24 ms on mixed grids, 1.24 ms on the outlier and
0.79 ms on rectangles for RTX. Use the paired CUDA event times above
for latency. On mixed grids, the main RTX attention forward and backward
kernels took 0.73 and 2.79 ms respectively across all six layers.

The older compiled LayerNorm/GELU classifier took 13.06, 13.48 and
11.20 ms with RTX attention in separate sessions. The current classifier
took longer on all three shapes. This comparison changes multiple model
and precision choices. A dedicated MLP comparison would be needed to
attribute that difference to SwiGLU.
The [MLP diagnosis](packed_mlp_diagnosis.md) measures the backward
recomputation cost, batch scaling and the 14,176-token alignment penalty.

## Reproduction

Prepare the [image cache and pinned FA4 source](packed_imagenette.md#reproduce)
first. Use a fresh output directory and a compatible visible GPU. The two
plan files must stay at the root of the experiment for the timing runs.

```bash
train=(python -m benchmarks.train_rms_imagenette --output runs/rms)
for tokens in 16384 14176; do
  "${train[@]}" --tune "$tokens"
done
for arm in bf16 mxfp8; do
  "${train[@]}" --arm "$arm" --data data/imagenette --fa4-source "$FA4" --seeds 913 914 915 916
done
probe=(python -m benchmarks.compiled_packed_imagenette --data data/imagenette --fa4-source "$FA4"
       --checkpoint runs/rms/bf16-913/final.pt)
for pack in standard resized; do
  "${probe[@]}" --pack "$pack" --output "rms-$pack.json"
  nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=repeat --cuda-graph-trace=node -o "trace-rms-$pack" \
    "${probe[@]}" --pack "$pack" --trace --output "rms-$pack-trace.json"
done
```
