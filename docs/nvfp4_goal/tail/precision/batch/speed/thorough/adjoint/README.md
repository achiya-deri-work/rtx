# D512 SiTU backward in token panels

The [ordered embedding and fused QKV follow-up](../update/README.md) reaches 1.308× at 16K and 1.325× at 32K on complete updates. At 8K, ordered embedding alone leads at 1.216×.

[Layer vs MXFP8](vs_mx.csv) · [Layer vs prior NVFP4](vs_prior.csv) · [Full updates](steps.csv) · [Screen](screen/) · [Kernel traces and counters](trace/) · [D512 scorecard](../directions.md)

**All three D512 H1280 sizes clear 1.35× separately in forward and backward on the measured boards.** The 8K result is borderline. The complete Muon updates are still below 1.30×. These schedules are experimental and selected explicitly for the benchmark.

## Measured layer speed

Every row includes RMS prenorm and its backward, both projections, SiTU, input and weight gradients, packing, stochastic rounding and dynamic scales. The MXFP8 control uses MXFP8 in both directions. Four interleaved groups follow the [original D512 protocol](../directions.md#reproduction) in each of two separate pairings. F+B uses the observed joint interval. Ratios use the reciprocal median of the four within-group time ratios. Both directions must pass in every group.

| Targets | NV / MX forward | Backward | Worst backward | F+B | Backward vs prior NV | F+B vs prior NV |
|---|---:|---:|---:|---:|---:|---:|
| [8K](d512-m8-1.json) | 1.850× | 1.353× | 1.3511× | 1.492× | 1.023× | 1.016× |
| [8K repeat](d512-m8-1-repeat.json) | 1.854× | 1.352× | 1.3504× | 1.491× | 1.025× | 1.017× |
| [16K](d512-m16-1.json) | 1.995× | 1.370× | 1.3633× | 1.542× | 1.119× | 1.088× |
| [32K](d512-m32-0.json) | 1.908× | 1.394× | 1.3896× | 1.534× | 1.113× | 1.082× |

The 8K repeat is a new process on the same GPU. Report it separately because the margin is smaller than ordinary run-to-run variation. The forward graph stays unchanged. Within-format forward ratios range from 0.993× to 1.005×.

## Complete model

The [16-block decoder](../directions.md) runs fullgraph Inductor with captured optimizer steps. Each comparison reuses the previously tuned RTX schedules and the same Muon product algorithms in both formats. The NVFP4 arm changes the SiTU backward schedule. MXFP8 and NVFP4 each reproduced their own initial weights, 53 scores, final model, FP32 master and optimizer state digest, and final RNG digest. This checks short replay equivalence. Longer learning on D512 remains separate.

| Targets | MX → NV ms | NV targets/s | Speed | NV warm peak change | Additional saving for 1.30× |
|---|---:|---:|---:|---:|---:|
| [8K](lt/d512-m8-1.json) | 20.05 → 16.60 | 493,578 | 1.208× | −20 MiB | 1.17 ms |
| [16K](lt/d512-m16-1.json) | 33.56 → 26.49 | 618,598 | 1.267× | −61.5 MiB | 0.67 ms |
| [32K](lt/d512-m32-0.json) | 65.87 → 52.09 | 629,075 | 1.266× | −116.6 MiB | 1.42 ms |

The peak compares incremental allocated bytes during warmup and graph capture against the earlier [full-width run](../lt/). The final column holds MXFP8 median time fixed. GPU 1 ran 8K and 16K, GPU 0 ran 32K. Five setup steps precede 48 timed updates per arm. Compilation and tuning are excluded. See the CSVs for medians, p95 and p99 over 16 samples per arm.

## Why panels help

The down projection input-gradient GEMM writes an FP32 hidden gradient. The next kernel reads it with the saved gate/up pairs and prepares both gradient orientations. At 32K the old temporary occupied 160 MiB and the first rows waited for the entire GEMM. The [experimental operator](../../../../../../../../benchmarks/d512_adjoint.py) reuses one temporary and consumes each panel immediately. Row outputs occupy consecutive slices. Transposed weight-gradient outputs shift the base pointer but retain the full reduction stride. Panel boundaries preserve the 128-row sign period. All panels finish before the original global scale computation and stochastic rounding.

- At 32K use 8,192 rows and 40 MiB of FP32 scratch. Only the panel size changes.
- At 8K and 16K use 4,096 rows and 20 MiB, the existing corrected reciprocal derivative and a 64 × 128 gate/up weight-gradient tile. This is a combined gain. The 16K exploratory 8,192-row schedule alone reached 1.320× backward. The [screen](screen/) measures the hidden GEMM and derivative on fixed inputs, including other panel widths and load policies.

| Targets | Hidden GEMM + derivative, µs | Backward DRAM reads, MB | Writes, MB | L2 traffic, GB |
|---|---:|---:|---:|---:|
| [16K](trace/d512-m16-1-counters.csv) | 181.3 → 134.5 | 232.2 → 186.7 | 229.0 → 159.7 | 1.288 → 1.398 |
| [32K](trace/d512-m32-0-counters.csv) | 385.7 → 287.2 | 611.5 → 474.4 | 465.9 → 438.8 | 2.798 → 2.792 |

The [16K](trace/d512-m16-1-timeline.csv) and [32K](trace/d512-m32-0-timeline.csv) Nsight Systems traces show four GEMM/derivative pairs in place of one. Durations are sums of kernel times from one replay. Nsight Compute measured one graph-level counter pass in a separate process with cache flushing and clock control disabled. Reduced DRAM traffic at comparable or higher L2 traffic supports better locality. Use the ordinary CUDA-event comparisons above for performance.

## Reproduction

Use the same Torch 2.15 and CuTe DSL environment as the [schedule search](../README.md#reproduce). The example runs 16K. For 8K change the name to d512-m8-1. For 32K use d512-m32-0 on GPU 0 with only the option --rows 8192. Choose a fresh destination.

```bash
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
speed=docs/nvfp4_goal/tail/precision/batch/speed
name=d512-m16-1
ref="$speed/$name.json"
out=results/adjoint/$name
mkdir -p "$out"
python -m benchmarks.screen_d512_adjoint "$ref" "$out/screen.json"
python -m benchmarks.compare_d512_adjoint "$ref" "$out/pair.json" --rows 4096 --corrected --gu-tile 64x128
python -m benchmarks.train_d512_adjoint "$ref" "$out/pair.json" "$out/step.json"
python -m pytest -q tests/test_d512_adjoint.py
python -m benchmarks.report_d512_adjoint
```

The report verifies the archived runs and regenerates their CSVs. The layer comparison checks all four gradients, output and generator state on original, changed and zero-row data. GPU tests compare the packed bytes and temporary BF16 scales directly. The FP32 screen protects against gross errors in either low-precision implementation.

For the [trace driver](../../../../../../../../benchmarks/profile_d512_adjoint.py) use separate processes for each tool. The [exporter](../../../../../../../../benchmarks/export_d512_adjoint.py) checks the selected pair digest against the archived JSON before updating the tables.

```bash
pair="$speed/thorough/adjoint/$name.json"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node --export=sqlite -o "$out/trace" python -m benchmarks.profile_d512_adjoint "$ref" "$pair" "$out/info.json"
ncu --profile-from-start off --replay-mode kernel --graph-profiling graph --cache-control none --clock-control none --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum -o "$out/traffic" python -m benchmarks.profile_d512_adjoint "$ref" "$pair" "$out/count.json"
ncu --import "$out/traffic.ncu-rep" --csv --page raw > "$out/traffic.csv"
python -m benchmarks.export_d512_adjoint "$name" "$out/trace.sqlite" "$out/info.json" "$out/traffic.csv"
```
