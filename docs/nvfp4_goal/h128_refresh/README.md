# H128 weight preparation and inference snapshots

On HOME RTX 5090s, building **only the forward weight layout** saves 48–49% of the incremental peak allocation when freezing one H128 expert bank for inference. Training still benefits from generating both orientations together. Delaying transposition moved time to backward and made the combined layer slower on all five shapes. No change to the training defaults or the 19/30 coverage count.

## Inference

The [constructor](../../../rtx/_frozen_situ.py) used to request both packed orientations of gate/up and down, then discard the transposes. The new [CuTe kernel](../../../rtx/kernels/situ_square_weights.py) uses four warps per 16×64 tile. It shares the 16×16 scale selection and forward layout with the training kernel. The transpose shuffles, staging, output operands and transposed scale stores are gone. The row-scaled paths are unchanged.

[Snapshot samples](snapshot.json) · [Setup percentiles and memory](snapshot.csv) · [Driver](../../../benchmarks/profile_situ_snapshot.py) · [Tests](../../../tests/test_frozen_situ.py)

| Experts / D | Peak MiB old → new | Retained MiB | GPU setup µs old → new | GPU gain | Wall µs old → new |
|---|---:|---:|---:|---:|---:|
| 128 / 768 | 41.19 → 20.94 | 20.25 | 66.73 → 49.47 | 1.349× | 114.0 → 95.9 |
| 64 / 1024 | 27.56 → 14.06 | 13.50 | 39.02 → 32.89 | 1.186× | 104.4 → 83.7 |
| 36 / 768 | 11.91 → 6.21 | 5.88 | 20.62 → 18.51 | 1.114× | 103.9 → 81.7 |
| 32 / 512 | 6.97 → 3.60 | 3.38 | 16.38 → 14.33 | 1.144× | 101.5 → 81.6 |

GPU 0. All times exclude first compilation. The wall column gives the median of 16 synchronized eager constructions per arm. GPU time is the median of 16 CUDA event observations per arm, each averaging 16 graph replays of that constructor's GPU operations. A repeats the old two-layout path and B uses the new one. All four groups favor B on all four banks. These are setup costs only. The prepared module runs the same kernels and stores the same bytes. Router, shared path and subsequent first-hit tuning are outside the measurement.

Peak and retained bytes are measured above a warmed allocator baseline with BF16 weights live. No increase in live allocation remained after deleting the repeatedly constructed modules. The replay checks replace both source tensors and compare all persistent buffers byte for byte against fresh dual-layout packing, including zero and very small values. Other tests cover nonaligned views, output panels, changing inputs and compiled reuse through `rtx.inference`.

## Training diagnosis

[Twelve Nsight Systems replays per phase](kernels.json) · [Plans and FP32 reference checks](configs.json) · [Isolated Nsight Compute counters](counters.csv)

Median kernel durations in µs on GPU 0. The scan includes token row equalization and the current tensor scales for both expert matrices. Packing includes both weight orientations. The gate includes SiTU, its saved BF16 pair and the packed activation. Down includes the projection panels, combine is the weighted FP32 reduction. Kernel medians need not sum to the median replay span.

| E × capacity | Tokens | Scan | Pack | Scatter | Gate | Down | Combine | Forward span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 × 256 | 8192 | 65.2 | 45.8 | 12.2 | 29.5 | 22.6 | 14.2 | 191.9 |
| 64 × 512 | 4096 | 39.5 | 30.4 | 12.7 | 33.3 | 27.9 | 14.5 | 160.0 |
| 36 × 1280 | 7680 | 23.5 | 12.9 | 13.3 | 32.1 | 29.0 | 15.8 | 128.4 |
| 32 × 1024 | 8192 | 15.8 | 9.1 | 7.5 | 22.1 | 13.5 | 8.8 | 78.1 |
| 32 × 512 | 4096 | 10.9 | 9.1 | 4.5 | 17.4 | 7.3 | 4.9 | 55.4 |

For E128 the first two columns of timing consume 58% of the span. An isolated warmed scan on GPU 1 reached 82.9% of sustained peak DRAM throughput, 78.3% occupancy and 90.0 MB L2 traffic. Gate/up and down packing used 40 registers each, 86.9% and 85.7% occupancy and 77.5% and 64.8% SM throughput. No local load or store sectors were observed. The counter replay had different cache residency from full training. Its 32.7 µs row scan is not a substitute for the full trace. DRAM byte counters were unavailable in that export.

### Experiments

[Full phase timings and percentiles against MXFP8](deferred_vs_mx.csv)

1. [256-bit loads and packed unsigned BF16 magnitude maxima](wide_peaks.json) matched all original factors. On GPU 0 the best E128 forward screen saved 2.8 µs, well short of the 51.8 µs gap. There was no consistent winning width across shapes.
2. [Deferring transpose](deferred.json) preserved packed bytes, outputs, four gradients and generator state. Without a gradient dependency the compiler [scheduled both transposes in forward](hoisted.json). Generated Inductor code confirmed it. The ordered probe passes dY as a scheduling dependency to the custom operator. The transpose reads only the original packed values and scales. These GPU 0 screens choose the fastest forward tile height out of 16, 32 and 64, with the same choice used for backward.

| E × capacity | Forward µs | Backward µs | Joint µs |
|---|---:|---:|---:|
| 128 × 256 | 191.3 → 177.4 | 240.6 → 259.5 | 432.0 → 436.7 |
| 64 × 512 | 162.8 → 151.7 | 248.1 → 262.4 | 411.0 → 414.2 |
| 36 × 1280 | 129.4 → 125.5 | 262.8 → 270.0 | 391.9 → 395.9 |
| 32 × 1024 | 78.4 → 76.9 | 155.9 → 159.5 | 234.4 → 236.4 |
| 32 × 512 | 56.7 → 54.4 | 91.8 → 96.4 | 148.3 → 151.0 |

3. [Schedule combinations](dynamic.json) screened twelve NVFP4 candidates on GPU 0 against the saved full MXFP8 control, prioritizing the slower normalized phase. Independent paired replays gave E128 **1.058× forward, 1.558× backward** and E36 **1.299×, 1.546×**. Neither passed. The [fixed outer scale](fixed.json) on GPU 1 is a separate six-candidate diagnostic. It changes the clipping policy. E36 reached 1.367× forward on the median but the slowest group was 1.340×. E64 and E128 reached 1.331× and 1.308×. No fixed case qualifies for the dynamic score.
4. [Gate pipeline screen](gate.json) compared TMA stages, unroll, warp counts and matrix load widths on GPU 0. E36 gained 1.2% forward and 0.3% joint from reducing unroll to one. E32 at 8K gained 0.6% forward and 1.0% joint with unroll two. The original E128 schedule won its screen. These small results do not justify a global switch.

The next opportunity at high expert counts is to obtain the exact current maximum while weights are already being written, measuring the producer and both consumers together. At smaller expert counts the gate and output path deserve separate work. In E32 at 4K, the two reuse packs alone still take 17.2 µs in backward. No single forward optimization can close both gaps there.

## Reproduction

Torch 2.15.0+cu132, CuTe DSL 4.9, SM120, Nsight Systems 2025.6.3 and Compute 2026.1.1. Use one idle card per process. Run from the repository root. Paired replays follow the [four-group timing protocol](../README.md#method). The two configuration screens use separate MXFP8 controls and different search budgets. No new training wins are claimed.

```bash
out=$(mktemp -d)
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4 CUDA_VISIBLE_DEVICES=0
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/trace" python -m benchmarks.profile_situ_h128 "$out/configs.json" 3 1 0 5 6
python -m benchmarks.report_situ_mx "$out/trace.sqlite" "$out/kernels.json"
python -m benchmarks.probe_situ_h128_peaks "$out/wide_peaks.json" 3 1 0 6 5
python -m benchmarks.compare_situ_deferred "$out/deferred.json" 3 1 6 0 5 --ordered
python -m benchmarks.probe_situ_h128_schedule "$out/dynamic.json" 1 3
python -m benchmarks.probe_situ_gate_schedule "$out/gate.json" 1 0 3 6
python -m benchmarks.profile_situ_snapshot "$out/snapshot.json"
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.compare_situ_deferred "$out/hoisted.json" 3 1 6 0 5
python -m benchmarks.probe_situ_h128_schedule "$out/fixed.json" 3 1 6 --fixed --depth 3
python -m benchmarks.report_situ_h128 "$out"
ncu --profile-from-start off --cache-control none --clock-control none --replay-mode application --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum -o "$out/counters" python -m benchmarks.profile_situ_h128 "$out/configs.json" 3 --counters
```
