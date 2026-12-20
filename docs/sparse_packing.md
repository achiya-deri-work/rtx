# NVFP4 input packing and MXFP8 expert backward

20 December 2026 · [Measurements and curves](sparse_packing.json.gz) · [Hybrid scales](sparse_outer_training.md) · [Weight writeback](sparse_writeback.md)

## What runs

The switches below are opt-in on the static 303M sparse encoder study.
Use hybrid scales and compact or wide execution. No general BalancedMoE
defaults or autotuner winners changed.

- `--rms-pack` computes D768 RMSNorm with a CuTe warp per token. It emits
  BF16 normalized values for routing and backward, FP32 inverse RMS,
  E2M1 data and row-major E4M3 scales. Each pair of lanes shares a
  16-value block maximum of the rounded BF16 values. The existing gather
  duplicates the packed token only after routing. This avoids a logical
  90 MiB of normalized-input reads per step on eight 7,680-token layers.
  Backward uses ATen's FP32 RMSNorm derivative with the saved inverse.
- `--fast-backward` changes the transposed MXFP8 weight preparation
  from 128 rows and four warps to 64 rows and eight warps. The route
  gradient warp reuses the checked token index from gradient preparation
  and unrolls its dot product, preserving accumulation order. The default
  boundary keeps incoming expert gradients in FP32.
- `--bf16-residual-grad` additionally moves the BF16 conversion of
  the expert contribution inside the autograd function. This lets
  gradient preparation and route-gradient reduction read BF16 directly.
  It requires the specialized backward. It changes compiled gradient
  numerics, so the speed comparisons report it separately.

The gate/up GEMM still stores BF16 preactivations. Both SwiGLU and SiTU
are separate PyTorch expressions compiled by Inductor. The optional
[fused SwiGLU](sparse_swiglu.md) path combines activation with packing
in a separate CuTe kernel. Neither is a GEMM epilogue. The backward
kernel evaluates the derivatives while producing MXFP8 operands.
In the first combined trace, kernels with `silu` in their names took
0.099 ms per step including associated work such as maximum reductions.
That figure excludes the gate/up GEMM, down GEMM and standalone quantizers.

## Why these schedules

An initial RMSNorm kernel summed four-element chunks in sequence. Its
median whole-model gradient difference reached 11.96%. The retained
version sums even and odd squares separately within three eight-element
chunks per lane, then uses the same warp butterfly as the D768 Inductor
kernel on this stack. An isolated check on 7,680 rows matched all BF16
values, inverse RMS values, packed bytes and scales. Other compiler
versions and reduction layouts may differ.

The schedule screen used the [trained fourth-block fixture](sparse_moe_profile.md)
with a synthetic hidden gradient for the isolated derivative kernel.
It tested register and asynchronous loads, warp-local transposes,
tile geometry, grouping and traversal. The repeat screen covered 55 schedules. Each matched
the corresponding reference bytes. The 64-row eight-warp weight
transpose took 42.9 µs versus 56.1 µs for the original in warm replay.
A token-first gradient tile order and single-group derivative kernel
also looked faster in isolation. In the complete five-replay Nsight
trace they took 0.714 and 0.400 ms per step compared with the prior
0.666 and 0.378 ms. Both changes were dropped. The final trace still shows a comparable
gradient preparation cost, so the two earlier regressions cannot be
attributed to scheduling alone.

| Kernel scope in ms per step | Hybrid, GPU 0 | Initial combination, GPU 0 | Final combination, GPU 1 |
|---|---:|---:|---:|
| Transposed weight packing | 0.520 | 0.476 | 0.478 |
| Incoming gradient and input packing | 0.666 | 0.714 | 0.716 |
| Activation derivative and packing | 0.378 | 0.400 | 0.384 |
| Route gradient | 0.618 | 0.475 | 0.478 |
| Standalone NVFP4 quantizers | 0.530 | 0.480 | 0.476 |
| Fused RMSNorm and packing | — | 0.096 | 0.091 |

The final trace used the second GPU. These times locate costs. Use the
same-device pairs below for speedups. The standalone quantizer row
excludes the separate baseline RMSNorm.

## Full-step comparisons

RTX 5090, Torch 2.15.0+cu132 and CuTe DSL 4.9. The control is hybrid
with compact moments, MXFP8 attention, NVFP4 expert forward, MXFP8
backward, separate SwiGLU packing and forward weight packing. This
is the D768, E60, top-4, H256 model with 15 × 512 bytes per update.
Each pair used the seed 841 step-12,000 checkpoint. The CUDA graph
timing includes loss, backward, clipping and AdamW with zero learning
rate. It excludes input staging, compilation and evaluation. Each arm
has 16 samples averaging ten replays each, with four-second gaps between
ABBABAAB / BAABABBA / BAABABBA / ABBABAAB. The paired speedup uses
the median ratio of group medians. The two GPUs ran separate pairs.
The gradient column is the median relative L2 difference between arms
on eight fixed batches. The archive retains all samples and same-arm
replay comparisons.

| Change | GPU | Control ms | Trial ms | Speedup | Gradient difference |
|---|---:|---:|---:|---:|---:|
| P3 RMS packing | 0 | 22.287 | 22.258 | 1.0013× | 0.700% |
| P4 backward | 0 | 22.282 | 22.196 | 1.0039× | 0.698% |
| P3 + P4 | 0 | 22.282 | 22.199 | 1.0038× | 0.720% |
| P4 with BF16 residual gradient | 0 | 22.286 | 21.997 | 1.0131× | 1.435% |
| P3 + P4 with BF16 residual gradient | 1 | 21.862 | 21.559 | 1.0140× | 1.465% |

Every retained comparison matched losses on all eight frozen windows.
Repeating a single graph produced median gradient differences of
0.66–0.74%. BF16 residual gradients pass the isolated check against
the same explicitly rounded upstream gradient. They differ from the
compiled model's usual FP32 gradient boundary by about twice replay
variation. Keep this option separate from the scheduling changes.
All timing differences are within the study's 2% tolerance. P3 added
no clear step gain on top of P4.

## Learning check

The seed 841 comparison uses 2,048 updates per run and a previously
measured hybrid control. Initial tensors, schedule, masks, validation
inputs and held-out streams were matched. The holdout has 32,351 masked
targets across 420 documents. Lower bits per target are better.

| Recipe | Validation | Native holdout | BF16 expert holdout | Native accuracy |
|---|---:|---:|---:|---:|
| Hybrid | 1.34926 | 1.05344 | 1.05386 | 78.41% |
| P3 + P4 | 1.35288 | 1.06425 | 1.06296 | 78.54% |
| P3 + P4 with BF16 residual gradient | 1.35600 | 1.06243 | 1.06133 | 78.21% |

Post-warmup training allocation peaks were 3,919, 3,921 and 3,932 MiB
respectively. No scale violations were recorded. One seed does not establish
convergence equivalence. Keep the baseline as the default.

## Reproduction

Use the same full FineWeb corpus and step-12,000 seed 841 checkpoint
as the [weight packing study](sparse_writeback.md). Hold weight packing
at its default of forward in both arms. Change either pair of flags to
`0 0` to isolate the other change. To test the BF16 variant add
`--bf16-residual-grad 0 1` to the timing command and
`--bf16-residual-grad` to training.

```bash
export CUTE_DSL_USE_EXTENSION_COMPILER=1 TORCHINDUCTOR_COMPILE_THREADS=1
python -m benchmarks.screen_sparse_backward "$FIXTURE" screen.json
python -m benchmarks.sparse_speed --checkpoint "$CHECKPOINT" --attention mxfp8 \
  --arms compact compact --outer-scales hybrid hybrid --rms-pack 0 1 \
  --fast-backward 0 1 --check-replays --repeats 10 --output pair.json
python -m benchmarks.train_sparse_mlm "$RUN" swiglu --attention mxfp8 \
  --execution compact --outer-scales hybrid --rms-pack --fast-backward \
  --steps 2048 --seed 841 --log-every 64 --eval-every 512 \
  --val-batches 32 --save-every 2048
python -m benchmarks.eval_sparse_mlm "$RUN" --arm swiglu
```

The archive includes the original screen, repeated screen, before and
after profiles, check windows and training metrics. Each profile lists
short kernel names, calls per step and mean cumulative milliseconds per
step. Reproduce the final profile by adding `--rms-pack --fast-backward`
to the existing Nsight Systems command in the weight writeback study.
