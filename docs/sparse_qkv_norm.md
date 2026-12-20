# QKV and RMSNorm training on the 303M sparse encoder

[Samples and per-seed measurements](sparse_qkv_norm.json) · [Original profile](sparse_stack.md) · [Earlier backward and routing changes](sparse_stack_optimizations.md)

The 303M encoder used **BF16 QKV** inside an otherwise MXFP8 attention
block. The slow MXFP8 MLP in the original profile was a separate H256
shared-expert experiment. No shared expert runs in the encoder timings.

## Full step

Each row is a separate paired run on an RTX 5090 with Torch 2.15.0+cu132
and CuTe DSL 4.9. Both arms include the earlier improvements, eight D768
blocks, 15 × 512 tokens, 12 bidirectional heads of width 64, top-4 of 60
H256 experts, hybrid NVFP4 forward and MXFP8 backward. The graphs run
clipping, compact AdamW and scale refresh at zero learning rate from the
seed 841 step 12,000 checkpoint. The original SwiGLU packing stays fixed.

| Change in this pair | Control | Candidate | Throughput |
|---|---:|---:|---:|
| BF16 QKV → vector MXFP8 QKV | 21.121 ms | 19.129 ms | 1.104× |
| Fixed default MXFP8 QKV → vector MXFP8 QKV | 19.327 ms | 19.134 ms | 1.010× |
| Warp RMSNorm backward with vector MXFP8 QKV | 19.147 ms | 18.591 ms | 1.030× |
| Warp RMSNorm backward with BF16 QKV | 21.151 ms | 20.637 ms | 1.025× |
| BF16 QKV → vector MXFP8 QKV and warp RMSNorm | 21.153 ms | 18.622 ms | **1.136×** |

That last pair moves from 363k to 412k tokens/s. Each arm has 16 CUDA
event samples of 10 replays, grouped ABBABAAB, BAABABBA, BAABABBA,
ABBABAAB with four seconds between groups. Times are sample medians.
Throughput ratios use the median of paired group time ratios. Compilation,
checkpoint loading and evaluation are excluded. The isolated tests below
use the same order with 96 replays per QKV sample and 128 per MLP sample.

## What changed

* **QKV.** The new CuTe `vector_quad` backward packer loads four BF16
  values per thread at a time and reads dY once. The on-chip transpose
  uses the SwiGLU saved-activation exchange. dY and its transpose each
  get independent MXFP8 scales over 32 elements. The same launch packs
  Wᵀ and Xᵀ. This preserves the quantization recipe without square
  scaling. An exploratory packing measurement went from 40.95 to
  26.61 µs. All four data buffers and four scale buffers matched byte
  for byte, including offset BF16 inputs. The vector recipe also uses
  ping-pong GEMMs.
* **RMSNorm.** The D768 backward replaces a serial reduction with four
  independent warps per block. Each warp accumulates four rows of gain
  gradients in registers. Inductor handles the final reduction. Passing
  both residual inputs to the next norm lets its backward return the
  FP32 expert gradient before rounding the skip gradient to BF16.
  The gain, inverse RMS and reduction arithmetic stay FP32. Forward uses
  the ordinary fused RMSNorm. The last model norm stays unchanged.

The isolated compiled QKV test uses seeded Gaussian BF16 tensors with
M/N/K = 7680/2304/768. It includes dynamic packing, forward, dX and dW.
The pinned vector recipe took **184.25 µs vs 408.84 µs BF16** (2.222×)
and **183.01 µs vs 212.41 µs fixed MXFP8** (1.165×). The updated quick
tuner selected `vector_quad` and tied the pinned recipe within 0.1%
on a second 5090, including a fresh process reusing the cache. The 1.165×
comparison uses disabled tuning on both sides.

Relative L2 differences for Y, dX and dW were each about 3.78% against
BF16 and zero against fixed MXFP8. All eight replay losses matched
exactly for each RMSNorm-only comparison and for vector vs fixed MXFP8.
Changing QKV precision and norm together produced 12.9–21.3% relative
L2 differences in whole-model gradients, much larger than repeated
runs of either arm. The isolated projection test cannot establish
training quality.

## Training from scratch

The [12,000-update study](sparse_qkv_long.md) adds a fourth arm with
BF16 QKV and warp RMSNorm plus a common QKV holdout evaluation.
See [graph timing](sparse_graph_timing.md) for the tuner follow-up.

The same seeds 841–843, initial weights, FineWeb stream, masks, optimizer
and learning-rate schedule were used for 2,048 updates per run (15.73M
tokens). The holdout uses 420 documents with 32,351 masked targets.
Here bits and accuracy use the native forward path of each checkpoint.

| Recipe | Validation bits | Holdout bits | Holdout accuracy | Mean train time |
|---|---:|---:|---:|---:|
| BF16 QKV | 1.34840 | 1.06643 | 78.388% | 45.04 s |
| Vector MXFP8 QKV | 1.35058 | 1.07360 | 78.192% | 41.17 s |
| Vector MXFP8 QKV and warp RMSNorm | 1.35468 | 1.07139 | 78.242% | 39.91 s |

The combined holdout changes were +0.00541, +0.00964 and −0.00017 bits
per masked target. Mean peak allocation rose by 142.7 MiB. These are
short runs with a small average quality cost. Both study flags remain
opt-in. The `swiglu_bf16` scores in the JSON switch expert arithmetic
only and keep each model's own QKV recipe. BF16 QKV plus warp RMSNorm
alone has replay checks, with no separate training series here.

## Shared H256 expert

On the fourth-block fixture the faster recipe saves MXFP8 gated
activations, uses ping-pong GEMMs and splits gate/up dW four ways
and down dW eight ways. The narrower down gradient needs more parallel
work. The tuner can try this combination on eligible SM120 shapes when
the caller already requested MXFP8 saved state. Recompute stays available.

| Paired control | Forward → vector | Forward + backward → vector | Training ratio |
|---|---:|---:|---:|
| MXFP8 quick with recompute | 45.23 → 38.16 µs | 217.13 → 178.31 µs | 1.218× |
| MXFP8 quick, saved MXFP8, fresh direct search | 65.80 → 38.30 µs | 222.36 → 175.56 µs | 1.267× |
| MXFP8 quick, saved MXFP8, fresh outer graph search | 37.07 → 37.01 µs | 178.73 → 178.23 µs | 1.003× |
| BF16 | 59.38 → 38.46 µs | 188.53 → 178.88 µs | 1.054× |

On this fixture the output matched the quick recompute arm exactly and relative L2
differences in each gradient were below 0.007%. These results include a
saved-state change. The 303M training runs do not qualify convergence
of a model with this extra expert.

### Tune for the deployment mode

The last two MXFP8 comparisons keep saved state fixed. Quick tuning tried
the same four candidates in both searches. Timing direct calls selected
`per_matmul`. Timing CUDA graph replay selected `vector_quad` and matched
the pinned schedule to within 0.3%. The default direct search remains
available for direct callers. For a graphed training loop, the module now accepts
`shared_measurement_mode="outer_capture"`. Alternatively, tune with
`rtx.autotune.mlp.tune_mxfp8_mlp` using `measurement_mode="outer_capture"`,
`backward_state="mxfp8"` and the actual input and shared weight tensors.
Pass `result.config` to `BalancedMoE` as `shared_config` alongside
`shared_backward_state="mxfp8"` and disable further tuning for this
fixed comparison. See `benchmarks/profile_sparse_shared.py`.

The first saved quick run in the existing cache environment took 634 µs.
Its search history was uncontrolled. The JSON retains it as `saved_pair`
for diagnosis. The table uses `saved_fresh` from an isolated empty cache.
The JSON also includes the four search observations under `mlp_search`.
Those observations only time the MLP. The paired rows above include
the shared branch addition.

## Reproduction

Use the [sparse training setup](sparse_swiglu.md) and its checkpoint
and block fixture. Use a fresh run directory for each seed and recipe.

```bash
python -m benchmarks.bench_sparse_qkv linear.json
python -m benchmarks.bench_sparse_qkv cold.json --quick-cache ./qkv-cache
python -m benchmarks.bench_sparse_qkv warm.json --quick-cache ./qkv-cache
python -m benchmarks.sparse_speed --checkpoint "$CHECKPOINT" \
  --arms compact compact --outer-scales hybrid hybrid --attention mxfp8 \
  --qkv bf16 vector --warp-norm 0 1 --check-replays --repeats 10 --output combined.json
for pair in vector_pair bf16_pair; do
  python -m benchmarks.profile_sparse_shared --variant "$pair" "$FIXTURE" "$pair.json"
done
python -m benchmarks.profile_sparse_shared --variant saved_pair --cache ./direct-cache \
  "$FIXTURE" saved_fresh.json
python -m benchmarks.profile_sparse_shared --variant graph_pair --cache ./graph-cache \
  "$FIXTURE" graph_pair.json
python -m benchmarks.train_sparse_mlm "$RUN" swiglu --attention mxfp8 \
  --execution compact --outer-scales hybrid --qkv vector --warp-norm \
  --steps 2048 --seed "$SEED" --log-every 64 --eval-every 512 \
  --val-batches 32 --save-every 2048
python -m benchmarks.eval_sparse_mlm "$RUN" --arm swiglu
```

Omit `--warp-norm` for QKV alone. Omit both new flags for the control.
The speed benchmark accepts two values per flag for independent arms.
