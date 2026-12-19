# Ragged GQA128 and saved-state training

19 December 2026 · working tree based on `9ecfce2` · RTX 5090 · Torch 2.14.1+cu132

[Paired timings, selected plans, trial evidence and kernel profiles](state_tuning.json.gz)
· [Training comparisons](../../benchmarks/review_training_paths.py)
· [Isolated backward profile](../../benchmarks/profile_ragged_gqa.py)

## Packed causal GQA128

The training sublayer fell from **4.216 to 3.625 ms** (1.163×).
All four groups favored the tuned plan, with speedups from 1.155× to
1.168×. The peak above the warmed baseline stayed at 144.75 MiB.
Output and all gradients matched exactly on this input.

The pack has 8 query heads, 2 KV heads and 16,384 tokens. Its lengths
are 512, 1,024, 1,536, 2,048, 3,072, 4,096, 2,816 and 1,280. Both arms
include separate Q, K and V projections, RMS normalization, RoPE, head
scaling, row-scaled MXFP8 Q/K, BF16 V, the output projection and backward.
The control uses ordinary RTX dispatch. The tuner kept the forward and
chose backward tile 3. This comparison isolates the schedule change.
It does not compare against FA2, FA4 or square-scaled attention.

| Pass | Default, µs | Interleaved, µs | Registers/thread | Active tensor-pipe cycles |
|---|---:|---:|---:|---:|
| dQ | 777 | 734 | 246 → 242 | 60.39% → 60.97% |
| dK + dV | 1,611 | 1,060 | 255 → 250 | 47.57% → 62.75% |

Kernel times are means over three separate profiler replays. CUDA events
around both passes gave medians of 2,377 and 1,783 µs over 12 replays.
The Nsight Compute percentages use active cycles as the denominator.
They do not measure whole-step BF16 peak FLOP utilization.

V and dO feed these two passes directly in BF16. The row reduction of
dO times O is separate and common to both. The isolated timing begins
after that reduction. A separate packed implementation took 2,441 µs
including prep, the combined main kernel, KV reduction and conversion.

Four query heads share each KV head. In the original dK/dV pipeline the
compiler reported 80 spills in a schedule probe. One buffering stage
removed the spills in that probe. Interleaving heads and sequences at
each tile and starting with the last causal queries and first keys puts
the longest work first. Each block retains the original summation order
and FP32 accumulators. The tuner tests this schedule with three forward
tiles for packed causal 8:2 D128 training with row-scaled Q/K, at most 64
slots and both bounds at most 8,192. The fixed default is unchanged.

## Saved products and preactivations

Both arms use the same input, weights, upstream gradient and saved format.
The control for NVFP4 SiTU applies a recomputation-tuned configuration to
saved training. The control for standalone MXFP8 SiLU gate/up applies a
forward-tuned configuration with the ordinary backward schedule. Both use
16,384 tokens, input width 512 and hidden width 1,024. SiTU includes a
down projection to 512. The standalone gate ends at the gated product.

| Workload | Control, ms | State-tuned, ms | Final speedup | First round | Peak in both arms, MiB |
|---|---:|---:|---:|---:|---:|
| SiTU, MXFP8 save | 0.8983 | 0.8204 | 1.093× | 1.099× | 144 |
| SiTU, BF16 save | 0.9063 | 0.8255 | 1.096× | 1.098× | 144 |
| Standalone gate, MXFP8 save | 0.5624 | 0.5277 | 1.064× | 1.066× | 129 |
| Standalone gate, BF16 save | 0.5400 | 0.5335 | 1.013× | 1.009× | 160 |

All four groups favored the tuned arm in both rounds on each shape.
The BF16 gate advantage is small. Every output and gradient matched
the corresponding control exactly. This compares schedules at fixed
precision. It says nothing about the accuracy cost of changing formats.

Both SiTU winners enabled backward overlap. For BF16 saves that was
the only configuration difference in the final round. Gate training
kept an unsplit dW. The measured improvement came with changes to the
forward schedule when paying for both preactivation writes and gradients.

Each training search used 12 trials. The explicit gate search split the
budget evenly between CTA-local quantization and prequantization. The
training tuners check outputs and every gradient against an independent
quantization-aware reference, then measure compiled graph replays.
Recomputation, BF16 saves and MXFP8 saves have separate evidence.
The final round calibrated the number of replays per sample with a
2 ms target after tiny-shape qualification exposed noisy short samples.
The archive also includes the initial round with fixed repeats.

## Small square regression check

For 4,096 × 512 → 512, BF16 linear took 45.8 µs and tuned MXFP8 took
48.5 µs (0.944× paired). Three groups favored BF16 and one favored MXFP8.
Peak allocation was 8.5 MiB for both and maximum relative L2 was 3.82%.
This remains a weak shape. Linear dispatch is unchanged.

## Reproduction

Each pair used one GPU, device 0 for GQA and gate/up and device 1 for
SiTU and linear. The four orders were `ABBABAAB`, `BAABABBA`, `BAABABBA`
and `ABBABAAB`, separated by four seconds. Each arm has 16 observations.
Speedup is the reciprocal median of the four group B/A ratios. The
archive includes p50, p95 and p99. With only 16 samples, tails are
descriptive. Timing excludes compilation, tuning and optimizer updates.
These checks do not measure convergence.

```bash
python -m benchmarks.profile_ragged_gqa --output backward.json
python -m benchmarks.review_training_paths --output runs/gqa ragged-text
python -m benchmarks.review_training_paths --output runs/gates \
  op-gatesaved_16384_512_1024 op-gatebf16_16384_512_1024
python -m benchmarks.review_training_paths --output runs/situ \
  op-situsaved_16384_512_1024 op-situbf16_16384_512_1024
python -m benchmarks.review_training_paths --output runs/square op-linear_4096_512_512
```
