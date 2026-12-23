# Current-step scale reductions for dense NVFP4 SiTU-GLU

Across eight layer shapes the new schedule improved forward by 1.036–1.351× and a complete forward and backward pair by 1.011–1.118×. The largest relative gain was at 2,048 tokens, width 768 and hidden width 256. All 32 paired groups favored the new schedule for forward and for the full pair.

## Paired measurements

The times below are medians in microseconds, from the previous schedule to the joint schedule. The final column counts groups won out of four for forward, backward and the full pair respectively. Each phase and the pair use independent medians.

| Tokens × width × hidden | GPU | F µs | F speedup | B µs | B speedup | F+B µs | F+B speedup | Wins F/B/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 × 512 × 1280 | 1 | 49.64 → 42.91 | 1.157× | 122.87 → 120.25 | 1.022× | 172.55 → 163.12 | 1.058× | 4/4/4 |
| 2048 × 768 × 256 | 0 | 28.44 → 21.05 | 1.351× | 61.33 → 59.26 | 1.035× | 90.00 → 80.50 | 1.118× | 4/4/4 |
| 8192 × 768 × 1536 | 0 | 123.79 → 114.19 | 1.084× | 331.31 → 330.31 | 1.003× | 455.02 → 444.61 | 1.023× | 4/4/4 |
| 8192 × 1024 × 2560 | 1 | 209.49 → 196.03 | 1.069× | 524.33 → 523.72 | 1.001× | 733.41 → 719.60 | 1.019× | 4/4/4 |
| 4096 × 1536 × 3072 | 0 | 197.96 → 183.34 | 1.080× | 458.43 → 460.70 | 0.995× | 656.27 → 643.96 | 1.019× | 4/0/4 |
| 4096 × 2048 × 3072 | 1 | 237.56 → 218.80 | 1.086× | 534.19 → 531.42 | 1.005× | 772.01 → 750.63 | 1.028× | 4/4/4 |
| 4096 × 3072 × 3072 | 0 | 329.22 → 307.80 | 1.070× | 749.65 → 751.58 | 0.997× | 1078.78 → 1059.69 | 1.018× | 4/1/4 |
| 4096 × 4096 × 3072 | 1 | 406.59 → 392.46 | 1.036× | 890.78 → 890.43 | 1.000× | 1297.18 → 1282.81 | 1.011× | 4/4/4 |

[GPU 0 samples](dense_situ_peaks/gpu0.json) · [GPU 1 samples](dense_situ_peaks/gpu1.json) · [Control schedules](dense_situ_pingpong/selected.json) · [Joint schedules](dense_situ_peaks/selected.json)

The [benchmark](../benchmarks/compare_situ_peaks.py) changes only `joint_peaks` in the [previous schedules](dense_situ_pingpong.md). It uses one HOME RTX 5090 per shape, Torch 2.15.0+cu132, CuTe DSL 4.9, fullgraph Inductor and CUDA Graph replay. Both arms use seed 713, BF16 boundaries, output width equal to input width, 1×16 forward scaling with 4/6 selection, alpha 0.5 and paired MS-EDEN backward. After warmup the order is ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Each observation averages eight consecutive training pairs. The timings include packing, preactivation saves, random draws and all gradients. They exclude compilation, optimizer work and normalization.

With RNG reset for each arm, the layer output, input gradient, gate/up weight gradient and down weight gradient were finite and elementwise equal on all eight shapes. The benchmark checks eager and captured compiled paths separately. See the [matched convergence check](dense_situ_peaks_training.md) for the effect during training.

## Implementation

The [CuTe kernels](../rtx/kernels/situ_eden_peaks.py) scan X, gate/up and down weights in one grid. One warp reduces each row and writes its peak. The X warps also emit the row equalizer and divide the peak by it. A second kernel reduces the three sets of partials and places the two GEMM factor pairs next to each other. The SiTU output retains its fixed 1/16 factor. The two projections can consume views of those pairs directly. The current batch supplies all three maxima.

The first version improved forward but its compiled backward slowed down on every shape. See the [initial GPU 0](dense_situ_peaks/initial0.json) and [initial GPU 1](dense_situ_peaks/initial1.json) pairs. A trace showed extra time in two generated gradient-scale reductions. The final implementation also vectorizes the forward partial reads and jointly scans the two corrected BF16 scale buffers for dX and gate/up dW. The two buffers have different orientations and independent maxima. Backward still costs 2.27 µs more at width 1536 and 1.93 µs more at width 3072. Both cases gain over 12 µs in the full pair.

The [autotuner](../rtx/autotune/situ_eden.py) starts with joint peaks for alpha 0, 0.5 and 1 and can switch back. Manual schedules retain the original default. Delayed scaling and other alpha values keep the existing implementation. The backward reduction runs only when joint rounding is enabled, both gradients are needed and the derivative kernel does not already supply partial maxima.

## Launch counts

Nsight Systems traced 12 CUDA Graph replays per shape on GPU 0. The [previous](dense_situ_peaks/before.json) and [joint](dense_situ_peaks/after.json) summaries store median kernel duration in microseconds per node. On all four traced shapes, forward went from 16 launches to 7. The new forward uses two reductions, three operand packs and two fused projections. Backward went from 23 to 21 launches for the 2048-token layer and from 21 to 19 for the other three. The paired times above include gaps between nodes.

## Reproduce

Run from the repository root on two idle SM120 cards. Use separate output files for each card.

```sh
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_peaks /tmp/situ-peaks-0.json --indices 0 2 4 6
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_peaks /tmp/situ-peaks-1.json --indices 1 3 5 7
python -m pytest -q tests/test_situ_eden.py
```
