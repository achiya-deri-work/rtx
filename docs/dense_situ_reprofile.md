# Dense NVFP4 SiTU-GLU after shape-specific tuning

See the [follow-up timing and counter measurements](dense_situ_tiles.md) for the three implemented optimizations.

On the HOME RTX 5090s, the fused hidden gradient, SiTU derivative and paired rotations account for 44% of backward kernel time on both 8,192-token layers. The smallest layer spends the most time on the two weight-gradient GEMMs. Keep distinct schedules in the tuner.

## Layer timings

Medians in µs over 50 uninstrumented CUDA Graph pairs on GPU 0 after 16 warmups. Each backward gets a fresh forward. F+B is the median of paired sums. The last column comes from the [earlier interleaved comparisons on GPU 1](dense_situ_partners.md). This run timed the tuned candidate alone.

| Tokens × input × hidden | Forward | Backward | B std dev | F+B | Previous B vs MXFP8 |
|---|---:|---:|---:|---:|---:|
| 2,048 × 768 × 256 | 32.46 | 69.38 | 0.79 | 101.86 | 1.728× |
| 4,096 × 512 × 1,280 | 63.01 | 137.49 | 1.58 | 200.40 | 1.478× |
| 8,192 × 768 × 1,536 | 151.84 | 337.89 | 1.49 | 490.03 | 1.720× |
| 8,192 × 1,024 × 2,560 | 271.74 | 557.31 | 2.21 | 829.06 | 1.827× |

Torch 2.15.0+cu132, fullgraph Inductor, CuTe DSL 4.9, adaptive 1×16 4/6, BF16 preactivations, paired RHT-128 and MS-EDEN with stochastic scale rounding. No norm, MoE or optimizer. The two smaller shapes use packed scales and K128 gradient GEMMs. The larger ones use scalar scale stores and K256. All four passed the gradient replay check, with minimum cosine 0.9665 between stochastic draws. This measures repeatability only. Warm replay showed zero additional PyTorch allocated bytes at peak or completion.

## Where time goes

Sums of per-node medians in µs across 12 Nsight Systems graph pairs on GPU 0. Columns follow the shape order above. Graph gaps and external RNG launches are excluded from kernel sums. Profiled sums and separate CUDA event medians can differ.

| Backward work | 2048 / 768 | 4096 / 512 | 8192 / 768 | 8192 / 1024 |
|---|---:|---:|---:|---:|
| Hidden gradient, derivative, rotations and correction | 13.86 | 46.62 | 146.16 | 245.62 |
| Both weight gradients | 16.19 | 28.45 | 57.47 | 100.27 |
| Input gradient | 4.10 | 10.67 | 34.75 | 73.07 |
| Four matching operands and scales | 11.07 | 24.53 | 52.42 | 82.66 |
| dY row and transpose | 6.75 | 8.19 | 22.91 | 28.90 |
| RNG, reductions and remaining factors | 8.26 | 10.86 | 16.16 | 23.54 |
| **Backward kernel sum** | **60.22** | **129.33** | **329.87** | **554.05** |
| Median gaps within backward graph | 4.10 | 3.65 | 3.68 | 3.82 |

| Forward work | 2048 / 768 | 4096 / 512 | 8192 / 768 | 8192 / 1024 |
|---|---:|---:|---:|---:|
| Gate/up GEMM, SiTU and hidden packing | 8.58 | 31.60 | 84.50 | 166.42 |
| Down GEMM | 3.89 | 8.27 | 19.90 | 39.23 |
| Input and weight packing | 8.00 | 10.85 | 23.26 | 36.54 |
| Equalization, maxima and factors | 7.38 | 8.27 | 20.64 | 29.81 |
| **Forward kernel sum** | **27.84** | **58.99** | **148.30** | **272.00** |

Compared with the [older fixed preparation profile](dense_situ_backward_after.json), backward kernel sums fell by 29.7%, 17.1%, 13.1% and 12.7%. Several schedules changed together. On the 4,096-token layer, the [preceding preparation profile](dense_situ_partners/timeline.json) had 43.28 µs across three gradient GEMMs versus 39.12 µs here. Operand preparation stayed near 24.5 µs and the fused derivative near 46.7 µs.

## Next experiments in order

1. **Optimize the fused backward kernel on the three larger shapes.** It accounts for 36.1%, 44.3% and 44.3% of backward kernel time. Nsight Compute measured 96 registers per thread, 35.4% occupancy, zero local load/store sectors, 4.5–9.0% tensor activity, 21.4–31.6% DRAM throughput and 10.9–13.5% barrier stalls. Time rotation and correction separately with controlled variants, then try reducing synchronization between halves. Saving 4.4% of the medium kernel would cover roughly the 2.04 µs gap to 1.5× in the prior pairing. Confirm with a new paired test.
2. **Test the forward gate/up shared-memory layout.** This kernel takes 54–61% of forward kernel time on the three larger shapes. It records 2.51M, 6.28M and 10.93M shared-memory bank conflicts and 14–16% barrier stalls. The [GLU epilogue](../rtx/kernels/situ_eden.py) uses a 64-float row stride. Same-column reads across rows can hit the same bank. Compare padding or XOR indexing with identical outputs. Whole-kernel counters cannot isolate the cost of those accesses.
3. **Specialize small weight gradients.** The two GEMMs launch only 12 and 24 blocks across 170 SMs, with 4.4% and 8.5% tensor activity. Try smaller output tiles before adding reduction workspace. Keep the split schedule for the small derivative as a control. Its hidden GEMM and two rotations cost 5.70, 4.03 and 4.13 µs respectively.

## Reproduction

[Schedules](dense_situ_reprofile/plans.json) · [Event samples](dense_situ_reprofile/events.json) · [All 150 graph nodes and counters](dense_situ_reprofile/report.json)

The report stores 64 forward nodes under `forward` and 86 backward nodes under `nodes`. GPU 1 collected counters with kernel replay and no cache flush or clock override. DRAM counters reflect cache reuse. Run from the repository root in the CUDA environment.

```bash
out=$(mktemp -d)
opts=(--arms eden --shapes 1 3 0 2 --plans docs/dense_situ_reprofile/plans.json)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_situ_backward "$out/events.json" --mode events "${opts[@]}"
CUDA_VISIBLE_DEVICES=0 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$out/timeline" python -m benchmarks.profile_situ_backward "$out/timeline.json" --mode timeline "${opts[@]}"
metrics=$(python -c 'from benchmarks.report_situ_backward import METRICS, EXTRA; print(",".join((METRICS | EXTRA).values()))')
CUDA_VISIBLE_DEVICES=1 ncu --profile-from-start off --replay-mode kernel --cache-control none --clock-control none --graph-profiling node --metrics "$metrics" -o "$out/counters" python -m benchmarks.profile_situ_backward "$out/counters.json" --mode counters "${opts[@]}"
ncu -i "$out/counters.ncu-rep" --csv --page raw --print-units base > "$out/counters.csv"
python -m benchmarks.report_situ_backward "$out/timeline.sqlite" "$out/counters.csv" "$out/report.json" --events "$out/events.json"
```
