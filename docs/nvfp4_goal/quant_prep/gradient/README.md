# E32 paired derivative with one maximum per orientation and CTA

The [study kernel](../../../../benchmarks/situ_e32_gradient.py) combines gate and up corrected BF16 scale maxima before the warp and CTA reductions. The two atomic maxima use the two words initialized by the [earlier hidden product](../../../../benchmarks/situ_adjoint_peaks.py). This removes both gradient scan launches. The measured change also includes the K256 hidden schedule. The older direct approach reduced gate and up separately.

| Tokens | GPU | Backward µs, prior → fused | Fused backward / MX | Update µs, prior → fused |
|---:|---:|---:|---:|---:|
| [4096](gradq4096gpu0.json) | 0 | 73.92 → 71.64 | 1.205× | 234.38 → 231.93 |
| [4096](gradq4096gpu1.json) | 1 | 71.86 → 70.07 | 1.200× | 229.98 → 227.81 |
| [8192](gradq8192gpu0.json) | 0 | 127.80 → 125.37 | 1.432× | 319.54 → 324.99 |
| [8192](gradq8192gpu1.json) | 1 | 124.92 → 121.49 | 1.482× | 315.71 → 318.90 |

All 16 groups improved backward. All eight 4K groups improved the full update, but the clipping and AdamW interval grew by 7–8 µs at 8K. Keep the prior 8K path. The 4K candidate still needs roughly 8 µs to reach 1.35×. These are isolated layer timings for current published weight summaries, not a model result. No optimizer settings or defaults changed.

The [driver](../../../../benchmarks/compare_situ_e32_gradient.py) restores the same parameters and seeds per sample and checks three updates with changing routes, gradients and inputs. Each timing is the pooled median of sixteen eight-update observations. Four paired groups interleave the NVFP4 schedules and full MXFP8 with four-second gaps. GPU 1 reverses order. Each row uses the same stored forward choice within a comparison. The [initial reduction](gx0.json), [4K follow-up](ga0.json) and [8K follow-up](ga1.json) are selection data. The confirmation uses a common schedule on both sizes. The [tests](../../../../tests/test_situ_fused_studies.py) check exact payloads and maxima with changing magnitudes, including a zero after a large value.

```bash
driver=benchmarks.compare_situ_e32_gradient
for n in 4096 8192; do
  CUDA_VISIBLE_DEVICES=0 python -m "$driver" "gradq${n}gpu0.json" --tokens "$n" --confirm --keys atomic_32_stream_low mx
  CUDA_VISIBLE_DEVICES=1 python -m "$driver" "gradq${n}gpu1.json" --tokens "$n" --confirm --keys atomic_32_stream_low mx --reverse
done
```
