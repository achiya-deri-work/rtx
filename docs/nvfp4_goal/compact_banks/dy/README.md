# Parallel preparation of the SiTU expert output gradient

The registered `64x64x128_parallel` schedule improved **8K E32 backward by 2.0–2.2%** and forward plus backward by 0.9–1.5% in compiled training. All eight paired groups improved in both measures. The [eager graph tuner](tuning.json) chose the serial schedule. Keep both options and leave defaults alone.

| RTX 5090 | F vs prior NVFP4 | B vs prior | Joint vs prior | F vs MXFP8 | B vs MXFP8 | Joint vs MXFP8 |
|---|---:|---:|---:|---:|---:|---:|
| [GPU 0](parallel0-0.json) | 0.986× | 1.020× | 1.009× | 1.240× | 1.283× | 1.268× |
| [GPU 1](parallel0-1.json) | 1.001× | 1.022× | 1.015× | 1.237× | 1.281× | 1.264× |

[Phase timings and group counts](phases.csv) include p50, p95 and p99 of 16 observations per arm per comparison. Each observation averages 24 forward and backward CUDA Graph replays. The [parent study](../README.md) gives the interleaving, warmup, seed replay, equal-load routing and full MXFP8 control. Here D512, H128, E32 and four routes give 1,024 slots per expert. Forward code is unchanged. The GPU 0 forward regression repeated across four groups. Its cause remains unresolved. The two phase goals remain open.

## What changed

The [registered operator](../../../../rtx/experimental_situ_moe.py) launches a token-axis pack on a second stream first. The caller scatters the unrotated row payloads. Each branch rounds FP32 to BF16 independently. The transpose applies signs after rounding and preserves RHT16 and the MS-EDEN correction. Both results are ready before the scale reductions. The serial path writes an 8 MiB BF16 temporary. Removing that temporary leaves the [resident allocation delta](prof0.json) unchanged at 36.126 MiB per graph pair. All three graphs showed zero allocation growth over 32 replays.

| GPU 0, median of 12 replays | Scatter µs | Token pack µs | Overlap µs | Pair span µs | Backward span µs |
|---|---:|---:|---:|---:|---:|
| Original | 19.46 | 13.01 | 0 | 32.70 | 142.34 |
| Direct, serial | 15.52 | 17.73 | 0 | 33.28 | 144.29 |
| Direct, parallel | 8.91 | 25.02 | 6.72 | 27.23 | 140.40 |

The [Nsight trace](trace0.json) and [overlap intervals](overlap.csv) show that part of the initial gain disappears downstream. The [serial comparison](direct0-0.json) gained only 0.1% backward. The two-stream FX prototype on [GPU 0](tile0-0.json) and [GPU 1](tile0-1.json) gained 2.2% and 2.7% backward. The table above reports the subsequent registered implementation.

All 55 [isolated schedules](screen.csv) agreed byte for byte on four outputs over five magnitudes, signed zeros and changed indices and signs. Each pressure sample zeroes a 128 MiB buffer before the timed replay. A warm sample averages 24 replays. The original copy won warm on both GPUs. The two-stream variant with the transpose submitted first won under pressure. The fused single-CTA-per-16-slots prototype took 39–41 µs warm, versus 21–23 µs for the original. Use the complete compiled graph for decisions.

The tuning candidate is restricted to this full balanced shape with current square weights. The E32 8K search revision is 33. GPU 1 measured 203.76 µs serial and 208.67 µs parallel in the eight-trial eager graph search. All eight trials passed and a second call reloaded the winner without advancing RNG. The compiled checks compare the forward output, four gradients and CUDA RNG bytes with changed inputs, weights and routing. No model-level convergence claim follows from these timings.

## Reproduce

Use the environment from the [parent study](../README.md). Run from the repository root.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for card in 0 1; do
    export CUDA_VISIBLE_DEVICES=$card
    reverse=()
    if ((card)); then reverse=(--reverse); fi
    python -m benchmarks.probe_situ_slot_dy "$out/all$card.json" 0
    for variant in tile parallel; do
        python -m benchmarks.compare_situ_compact_banks "$out" 0 --variant "$variant" "${reverse[@]}"
    done
done
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.compare_situ_compact_banks "$out" 0 --variant direct
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/prof0" python -m benchmarks.profile_situ_compact_banks "$out/prof0.json" 0 --dy-study
python -m benchmarks.report_situ_mx "$out/prof0.sqlite" "$out/trace0.json"
python -m benchmarks.report_situ_slot_dy "$out"
CUDA_VISIBLE_DEVICES=1 python -m pytest -q tests/test_situ_parallel_dy.py tests/test_situ_scatter_dy.py tests/test_situ_partner_tile.py tests/test_situ_compact_banks.py
```
