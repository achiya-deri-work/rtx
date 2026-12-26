# E32 optimizer packing with matched backward scheduling

[E32 gate scheduling and packing](../../transfer/finish/backward/gate/README.md) cleared 1.35× full MXFP8 separately for forward and backward in all 24 groups at 8K. At 4K backward reached 1.139–1.140×. With the same gate schedule and balanced graph construction order, each AdamW writer beat fresh NVFP4 in 44 of 48 complete update groups. These are isolated routed layers. The measurements below use the earlier schedule.

**Keep the per-bank writer for this two-bank layer.** It beat fresh packing in all 16 paired groups of each of two runs. The new grouped finalizer wins in the [eight-bank decoder](../README.md). In this small isolated graph it tied fresh packing on one card at 8K because a slower clipping reduction consumed the saving.

## First comparison

All paths use the [same two-stream backward, four product schedules and Torch RNG rewrite](../../transfer/finish/backward/README.md). D512, top four, 32 H128 experts, preassigned routes, AdamW. Times are pooled medians in µs including gradient clipping and weight preparation. Ratios are medians of four paired group ratios. The per-bank and grouped paths both prepare the two weight layouts during the optimizer step.

| Tokens | GPU | Fresh | Per-bank | Grouped | Per-bank vs fresh | Grouped vs fresh | Per-bank vs fresh, backward only |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | 245.04 | 240.71 | 240.10 | 1.0184× | 1.0212× | 1.0001× |
| 4,096 | 1 | 241.38 | 238.51 | 235.41 | 1.0127× | 1.0250× | 0.9909× |
| 8,192 | 0 | 341.38 | 329.66 | 326.81 | 1.0345× | 1.0449× | 0.9999× |
| 8,192 | 1 | 326.15 | 320.58 | 326.96 | 1.0189× | 0.9997× | 1.0000× |

On GPU 1 at 8K, grouped saved 11.05 µs in forward and 0.31 µs in backward. Its AdamW window took 11.65 µs longer, enough to erase the gain. All three backward graphs launched the same 18 kernels by count. The held weights are available in all three graphs. The forward saving varies with how effectively fresh weight packing runs alongside the input scatter.

[Protocol](protocol.md) · [Group ratios, p50, p95 and p99](timing.csv) · [Initial standalone trace](kernels.json)

## Why the clipping cost matters

The [allocation control](../../../../../../benchmarks/probe_situ_bank_buffers.py) keeps all arms resident in the original construction order. It adds a per-bank optimizer graph using the grouped graph's exact weights, gradients, moment tensors, packed outputs, scales and forward/backward captures. Graph-private temporaries remain independent. Both optimizer captures matched after 12 changing updates. Four interleaved groups restore the same initial state and RNG before each six-update observation. The table reports profiled medians in µs from 26 replays after four warmups. For the update and publication columns we sum the individual kernel medians.

| GPU 1, 8K | Torch gradient norm main kernel | Weight update kernels | Scale publication |
|---|---:|---:|---:|
| Fresh | 6.93 | 88.13 | Included in next forward |
| Per-bank | 6.43 | 88.24 | 5.39 |
| Grouped | 14.02 | 89.36 | 3.26 |
| Per-bank on grouped buffers | 14.06 | 87.62 | 5.25 |

The expensive norm followed the buffers when switching finalizers. With storage held fixed, the grouped optimizer stage gained 1.05% on GPU 0 and 0.28% on GPU 1, winning four of four groups on each. Complete update gains were 0.34% and 0.12%, with one losing group on GPU 1. These results identify the expensive launch and show that changing publication alone does not cause the norm slowdown. They do not establish a specific cache or physical memory mapping mechanism.

Two follow-ups narrowed the explanation. A [two-pointer finalizer](../../../../../../benchmarks/compare_situ_bank_pair.py) keeps separate scale buffers and launches one CTA per bank together. The [repeat](pair/timing.csv) still tied fresh packing at 8K on GPU 1 (0.9998×). The original per-bank implementation again won all groups against fresh by 1.12–3.65% across shapes and devices. [Reversing the gradient list](../../../../../../benchmarks/probe_situ_clip_order.py) while restoring the original norm reduction order was exact, but changed the slow kernel from 14.00 to 14.05 µs. Keep the original order. Changing the order, the capture or the allocation can produce different results. These are screening observations on two cards.

[Common-buffer timings](common.csv) · [Kernel durations](optimizer.csv) · [Gradient order](clipping.csv) · [GPU 0 trace](common0.json) · [GPU 1 trace](common1.json)

## Reproduction

Use the [E32 setup](../../transfer/finish/backward/README.md) with Torch 2.15.0+cu132, CuTe DSL 4.9, CUDA Toolkit 13.2 and two idle HOME 5090s. The [driver](../../../../../../benchmarks/compare_situ_e32_pack.py) matches both delayed encoders against separate packing on changed inputs and checks exact state equality between them after each group. The fresh arm uses current scale history. The grouped writer uses one two-CTA kernel for these two banks. In the repeat the grouped column denotes the paired pointer implementation.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH MAX_JOBS=2
out=$(mktemp -d)
export TORCH_EXTENSIONS_DIR="$out/extensions"
for gpu in 0 1; do
  export CUDA_VISIBLE_DEVICES=$gpu
  rev=()
  if ((gpu)); then rev=(--reverse); fi
  python -m benchmarks.compare_situ_e32_pack "$out" "${rev[@]}"
  python -m benchmarks.probe_situ_bank_buffers "$out/common$gpu.json" "${rev[@]}"
  python -m benchmarks.compare_situ_bank_pair "$out/pair" "${rev[@]}"
  python -m benchmarks.probe_situ_clip_order "$out/clip$gpu.json" "${rev[@]}"
done
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_situ_e32_pack "$out/kernels.json"
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_e32_pack "$out"
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_e32_pack "$out/pair"
```
