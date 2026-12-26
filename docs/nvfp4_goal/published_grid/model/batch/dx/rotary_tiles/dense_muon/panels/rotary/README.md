# QKV projection, RMSNorm and RoPE on E128

[Direct seed reuse in projections and SiTU](projection_rng/README.md) lifted complete 32K E128 training to **1.313× MXFP8 with Muon and 1.345× with AdamW** over three seeds per optimizer. All eight interleaved groups and 173/174 sustained windows cleared 1.30×. The implementation preserved all 23,368 overlapping NVFP4 training triplets. Fixed-token quality is unchanged. The pass is specific to the measured Torch 2.15 Inductor graphs and remains experimental.

The [three-seed scale comparison](neighbors/README.md) uses these corrected schedules for 32K training. All 12 ordinary controls reproduced the corresponding earlier 3,000-step histories. The additional forward scales remain experimental.

## Current result with the Muon correction

The [optimizer replay](../learning/README.md) found a change in one BF16 norm on a different seed. The current solver preserves the independent norm reductions while batching the five matrix iterations. Both corrected training runs retained all 524 training triplets and all five validation readings within each precision on seed 711. These paired tests use the selected schedules below.

| Tokens | MXFP8 ms | NVFP4 ms | F+B | Update | Four groups | NVFP4 targets/s |
|---|---:|---:|---:|---:|---:|---:|
| [32K](guard1.json) | 39.087 | 30.359 | 1.363× | 1.288× | 1.284–1.294× | 1,079,359 |
| [64K](guard0.json) | 74.436 | 56.739 | 1.354× | 1.312× | 1.298–1.315× | 1,155,044 |

Compared with the stream run before the correction, medians increased by 60–66 µs across both formats and sizes. Keep the corrected solver. The 32K update needs another 0.292 ms saved specifically in NVFP4 to meet 1.30× at fixed MXFP8 time. Saving equal time from both arms would require 1.264 ms.

## Original training comparison

[Complete updates](steps.csv) · [All isolated schedules](screen.csv) · [32K run](update1.json) · [64K run](update0.json)

Streaming 16K rows at 32K and 8K at 64K won for both formats when including attention. The isolated advantage transferred only partly to training. Each complete-update speedup compares the two precisions within the same interleaved run. The before and after schedules ran at different times, so small differences between them can include clock variation.

| Tokens | Schedule | MXFP8 ms | NVFP4 ms | F+B | Update | NVFP4 targets/s |
|---|---|---:|---:|---:|---:|---:|
| 32K | Original | 39.093 | 30.395 | 1.361× | 1.286× | 1,078,056 |
| 32K | Stream | 39.021 | 30.299 | 1.364× | 1.288× | 1,081,487 |
| 64K | Original | 74.889 | 57.049 | 1.354× | 1.313× | 1,148,768 |
| 64K | Stream | 74.371 | 56.676 | 1.350× | 1.312× | 1,156,323 |

At 32K the four group ratios range from 1.284× to 1.294×. At 64K they range from 1.298× to 1.315×. Each format retained every training triplet and all five validation results from its own 524-step original. The schedule is experimental. Reaching 1.30× at 32K requires another 0.283 ms saving specific to NVFP4 or 1.225 ms saved in both arms.

| Tokens | Format | Projection through RoPE, µs | Through attention, µs | Selected stream tile including attention |
|---|---|---:|---:|---|
| 32K | NVFP4 | 277.13 → 201.02 | 433.59 → 377.41 | K256 full N |
| 32K | MXFP8 | 385.12 → 322.49 | 542.20 → 490.27 | n1 |
| 64K | NVFP4 | 554.9 → 432.83 | 878.3 → 786.61 | K256 full N |
| 64K | MXFP8 | 820.18 → 696.12 | 1,156.16 → 1,041.40 | n2 |

Each screen column uses its own fastest variant. All four schedules selected with the attention consumer beat their control in all ten rounds. The training script requires at least nine faster rounds and a 1.03× median speedup through attention. It keeps the independent backward schedules unchanged.

## Before attention backward

The [earlier grouped Muon traces](../../README.md) show a gap in the kernel timeline before every BF16 attention backward. Joining CUDA memory operations to the kernel intervals reveals four buffer clears per step. At D768 each clear covers exactly one FP32 element per token and channel. [The exposed time](clears.csv) counts only the part between the last kernel on any stream and the start of the attention backward kernel. The table gives medians of per-update sums across 12 measured graph replays per configuration. These are traced times before the SiTU panel change.

| Format | Tokens | Size per clear | Interval per step | Clearing per step | Remaining time |
|---|---:|---:|---:|---:|---:|
| MXFP8 | 32K | 96 MiB | 157.89 µs | 156.05 µs | 1.84 µs |
| NVFP4 | 32K | 96 MiB | 178.58 µs | 177.20 µs | 1.47 µs |
| MXFP8 | 64K | 192 MiB | 370.62 µs | 368.78 µs | 1.87 µs |
| NVFP4 | 64K | 192 MiB | 390.35 µs | 388.86 µs | 1.47 µs |

Removing the entire 32K NVFP4 clear would save at most 0.177 ms at the observed timings. The complete step needs 0.324 ms at fixed MXFP8 time. Any benefit shared with MXFP8 would narrow that gain further.

## Forward experiment

The raw projection is 144 MiB at 32K and 288 MiB at 64K. Training keeps it for backward. The experiment changes when the QK kernel reads it. It either visits the last projected rows first, packs the input once and alternates projection and RoPE, or alternates packing, projection and RoPE. We pack the weight once. Whole 512-token sequences preserve rotary positions. The kernel writes directly into the two full output planes. The original raw shape and strided V view survive. The experiment uses synthetic BF16 operands with identical initialization for every variant.

For each format, compare the original complete schedule against 28 alternatives. Test 2,048 through 16,384 tokens per panel. Run once through RoPE and separately through causal BF16 SDPA to detect changes in cache locality at the consumer. Require byte agreement with that format's original outputs on both the initial data and a graph replay with zeros inserted into X and W. One observation averages 16 CUDA Graph replays. Alternate forward and reverse order, discard the first two rounds and keep ten. This is a screening experiment. Only a held-out training comparison can qualify an update change.

## Reproduction

Use the [same environment and GPU mapping](../../protocol.md). Set OUT to a new directory immediately below a copy of the [panel records](../README.md). Set TRACES to the directory containing the two exported Nsight Systems databases. Run the loop for each GPU and the reports after both finish.

```bash
export CUDA_VISIBLE_DEVICES=$gpu CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
m=$((65536 >> gpu))
modes=(mx nv)
if [ "$gpu" = 1 ]; then modes=(nv mx); fi
for mode in "${modes[@]}"; do
  flags=()
  if [ "$mode" = mx ]; then flags+=(--mx); fi
  python -m benchmarks.screen_situ_rotary_panels "$m" "$OUT/$mode$gpu.json" "${flags[@]}"
  python -m benchmarks.screen_situ_rotary_panels "$m" "$OUT/$mode${gpu}attn.json" "${flags[@]}" --attention
done
python -m benchmarks.report_situ_rotary_panels "$OUT" --traces "$TRACES"
python -m benchmarks.report_situ_rotary_panels "$OUT"
```

Use the device-specific config arrays from the [grouped Muon protocol](../../protocol.md). Keep copies of the two archived pre-correction update files in OUT. Run the first command on each device for the corrected comparison. Run the second command once after both finish.

```bash
python -m benchmarks.compare_situ_h128_scale "$OUT/guard$gpu.json" "${config[@]}" --hidden-panels --rotary-panels "$OUT"
python -m benchmarks.report_situ_rotary_panels "$OUT" --guarded
```
