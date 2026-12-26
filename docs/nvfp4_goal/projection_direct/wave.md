# D512 projection follow-up on both HOME 5090s

## One math group for a short output grid

A 4,096 × 512 by 512 × 512 product has 128 output tiles at 128 × 128. Each 5090 has 170 SMs, so the original ping-pong CTA never assigns a second tile to its second math group. The [single-group experiment](../../../benchmarks/probe_projection_wave.py) keeps the warp MMA distribution and input staging. It launches 256 threads, gives the only math group both output slots and guards against grids that would need another iteration.

The [prepacked screen](owave.json) compared two existing kernels, 12 single-group configurations and six direct-store configurations. K128 with 64 × 64 stores, two output slots and three or four input stages took 4.416 µs versus 4.512 µs for the prior K256 wide stores. Direct stores took 12.03–12.26 µs. All schedules matched BF16 outputs including three fresh input replays. Medians use 12 samples of 64 replays. This is a GEMM screen on GPU 0.

The [packing screen](olane.json) on GPU 1 compared 12 [single-lane variants](../../../benchmarks/probe_projection_lane.py) with the original two-lane pack and a [corrected reciprocal](../projection_pack.md). Each lane loads 16 BF16 values with a 32-byte read and writes both 32-bit words plus one scale. All checks matched packed bytes for a sweep over finite BF16 peak magnitudes and three fresh draws. The best single-lane candidate took 2.240 µs on O versus 2.303 µs for the original and 2.171 µs for the two-lane reciprocal. QKV took 2.559, 2.559 and 2.495 µs respectively. Medians use 16 randomized samples of 32 replays.

[Full projection driver](../../../benchmarks/compare_projection_wave.py) · [GPU 0](dswave0.json) · [GPU 1 reversed](dswave1.json)

The combined candidate uses the two-lane reciprocal with the single-group GEMM. The NVFP4 control is concurrent Direct with the original pack. The third arm uses MXFP8 forward and backward. Each arm selects four plans by joint time before held-out measurement. For the new arm, cross three or four input stages with two dW tiles. Both NVFP4 arms retain BF16 operands and prepare backward columns during stochastic gradient-scale rounding. Both use dW first. Three changing inputs per new schedule matched the original outputs, gradients and final RNG state.

| GPU | F / B / joint vs MXFP8 | F / B / joint vs concurrent NVFP4 | Worst joint group vs NVFP4 |
|---|---:|---:|---:|
| 0 | 1.123 / 1.419 / 1.334 | 1.019 / 1.015 / 1.017 | 1.010 |
| 1 | 1.219 / 1.433 / 1.374 | 1.080 / 0.993 / 1.015 | 0.999 |

The joint median improved modestly on both boards. The schedule misses 1.35× forward. One group was slightly slower than the incumbent. Keep this change experimental. The comparison changes packing and the store together and cannot assign their individual contributions.

## Overlap native random draws with gradient preparation

[Driver](../../../benchmarks/probe_projection_rng_overlap.py) · [GPU 0](dsrng0.json) · [GPU 1 reversed](dsrng1.json)

The two dY orientations and peak values are independent of rounding draws. Issue native CUDA uniforms on a side stream, then join before rounding and column preparation. Compare both dispatch orders, select by joint time, and validate against the serial native generator with identical replay inputs. Both gradients and final RNG state matched for three seeds. Repeated backward replays produced fresh gradients, and restoring the starting RNG reproduced both gradients. Inductor uses its own lowering for the separate compiled control. The native and Inductor random sequences can differ. Raw timings label the control and intervention with the shared runner's mx and nv keys. Both here use NVFP4.

| Projection | GPU 0 joint vs Inductor / native serial | GPU 1 joint vs Inductor / native serial |
|---|---:|---:|
| 4K D512 O | 1.012 / 1.017 | 0.994 / 0.957 |
| 4K D512 QKV | 0.989 / 0.986 | 0.994 / 0.987 |

No consistent gain. All paired tests in this note use separate fullgraph forward and backward CUDA Graphs, 12 replays per observation and 16 observations per arm. Groups follow ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups.

## Reproduction

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_projection_wave "$out/owave.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_projection_lane "$out/olane.json"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_projection_rng_overlap "$out/dsrng0.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_projection_wave "$out/dswave1.json" --reverse
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_projection_wave "$out/dswave0.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_projection_rng_overlap "$out/dsrng1.json" --reverse
```
