# H128 final weight packing and input scatter

**E36 with 7,680 local tokens now clears 1.35× in both directions with dynamic scales.** All eight forward groups passed, with a floor of 1.362×. The [training scorecard](../coverage.csv) advances to **22/30**. E32 still misses both directions and E64 at 4K misses forward. The fixed outer scale experiments remain separate.

## Full layer

[GPU 0](jreg0.json) · [GPU 1](jreg1.json) · [Group ranges and p50/p95/p99](../scorecard.csv)

Two HOME RTX 5090s, SM120, Torch 2.15.0+cu132 and CuTe DSL 4.9. Both arms use BF16 inputs, dynamic weight preparation, the same fixed balanced assignment and FP32 weighted reduction. Backward includes gradients to the inputs, both weight banks and the route weights. The router, shared experts, optimizer, compilation and tuning are outside these measurements. Speedup is the reciprocal median of four candidate/control time ratios. Each group uses four observations per arm, 12 full training graph replays per observation. The groups are ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. GPU 1 reverses capture and comparison order.

| E / tokens / k / D | GPU | F vs prior NV | F+B vs prior NV | F vs MX | B vs MX | F+B vs MX |
|---|---:|---:|---:|---:|---:|---:|
| 36 / 7680 / 6 / 768 | 0 | 1.0057 | 1.0056 | 1.3680 | 1.6687 | 1.5694 |
| 36 / 7680 / 6 / 768 | 1 | 1.0224 | 1.0093 | 1.3905 | 1.6976 | 1.5987 |
| 64 / 4096 / 8 / 1024 | 0 | 1.0127 | 1.0010 | 1.2523 | 1.8178 | 1.6057 |
| 64 / 4096 / 8 / 1024 | 1 | 1.0042 | 1.0018 | 1.2638 | 1.8597 | 1.6346 |
| 32 / 4096 / 4 / 512 | 0 | 1.0390 | 1.0151 | 1.1436 | 1.0076 | 1.0562 |
| 32 / 4096 / 4 / 512 | 1 | 1.0233 | 1.0067 | 1.1336 | 1.0050 | 1.0508 |
| 32 / 8192 / 4 / 512 | 0 | 1.0148 | 1.0013 | 1.2577 | 1.1990 | 1.2185 |
| 32 / 8192 / 4 / 512 | 1 | 1.0154 | 1.0052 | 1.2520 | 1.2298 | 1.2371 |

The top-level MX arm is full MXFP8. Inside the incumbent comparison, MX denotes the earlier NVFP4 schedule with separate launches. The new schedule was faster than prior NVFP4 in 31/32 forward groups and 30/32 joint groups. The E64 joint effect is small. Backward code is unchanged. These are throughput results for the given plans, with no new learning comparison.

## Implementation and correctness

The [mixed grid](../../../rtx/kernels/situ_overlap.py) begins after the previous launch has published the input and second weight maxima. Before this change the second bank and input scatter ran sequentially. Now each block independently packs one 64 × 64 weight tile or runs 16 [scatter warps](../../../rtx/kernels/situ_grouped_scatter.py), each responsible for 256 input channels. A warp quantizes once and replicates that payload to the assigned slots.

For S scatter blocks among T total blocks, define a(i) = floor(i S / T). Block i runs scatter a(i) if a(i+1) exceeds a(i), and weight tile i − a(i) otherwise. Each increment is zero or one and a(T) = S. Both index ranges are covered once, the weight barrier is uniform within a block, and the two branches write disjoint buffers. Large index products use 64-bit arithmetic. The [registered operation](../../../rtx/experimental_situ_moe.py) accepts the optional permutation and exposes all additional outputs to its fake implementation. Only dynamic square H128 plans with full balanced slots, grouped scales and block maxima enable the joint option.

The two NVFP4 plans matched exactly on outputs, all four gradients and CUDA random state on three changed draws per comparison. [Tests](../../../tests/test_situ_overlap.py) also change permutations during graph replay, prefill destinations, compare every output byte with separate launches, exercise both bank orders, check operator registration and compare compiled derivatives. The final GPU run passed 99 tests, including the scorecard, square and reuse suites.

## Tuning

[Initial five searches](jtune0.json) · [Revised E32 opening](jtune32.json)

The [tuner](../../../rtx/autotune/situ_experts.py) offers the joint grid under revision 24. The four measured schedules were recovered by fresh eight-trial searches on GPU 0. E36 and E64 paired it with the corrected gate and wider stores. The original E32 search chose joint scatter with different gate or panel settings. Adding the benchmarked alternatives to its first eight trials selected the register gate at 4K and the unpanelled TMA gate at 8K. The 4K gate difference was just 0.03 µs in the search. Treat those gates as tied. All 56 trials succeeded, and cached calls recovered the winners with unchanged RNG state.

E128 at 256 slots stayed on the earlier down-first streaming schedule. The preliminary mixed-grid preparation screen slowed that workload, so the search keeps its separate launches early. The new grid is still available for longer searches. The E128 training score uses the [previous registered measurement](../retention/README.md).

## Reprofile

[Timeline by kernel](jtrace.json) · [Schedules, oracle checks and live memory](jplans.json) · [E32 hardware counters](counters.csv)

Nsight Systems on GPU 1 captured 12 replays per phase for each schedule. The following medians are in µs. Profiling changes the execution timings. The unprofiled comparisons above determine qualification.

| E / tokens | F launches old → new | Old pack + scatter | Joint kernel | Old → new F span | New B span |
|---|---:|---:|---:|---:|---:|
| 36 / 7680 | 10 → 9 | 16.77 | 15.55 | 115.58 → 114.26 | 243.30 |
| 64 / 4096 | 10 → 9 | 20.16 | 17.97 | 133.76 → 134.26 | 228.48 |
| 32 / 4096 | 8 → 7 | 6.64 | 5.94 | 45.87 → 44.03 | 83.63 |
| 32 / 8192 | 8 → 7 | 9.89 | 8.82 | 70.37 → 69.04 | 145.14 |

All 3,456 kernel records mapped to the intended phases. The trace contains 288 graph launches, 192 vectorized elementwise launches and one final device synchronization. No CUDA copy activity was recorded. PyTorch peak and end allocation above the already live graphs stayed at zero during 12 warm replays per arm. This excludes setup and the storage retained by the graphs.

### E32 at 8K

Nsight Compute application replay on GPU 1 measured a single full update of the expert layer with the selected schedule. No clock control or cache flush. The Python package was unavailable, so the CLI collected three application passes. DRAM and L2 traffic below use decimal MB. Per-kernel writeback can include evictions of earlier data. Times come from Systems, separately from these counters.

| Backward stage | µs | DRAM read / write | L2 | Registers | Occupancy |
|---|---:|---:|---:|---:|---:|
| dY scatter | 19.54 | 16.79 / 9.09 | 34.91 | 27 | 84.6% |
| dY transpose | 12.67 | 0.15 / 17.20 | 52.20 | 39 | 84.5% |
| Hidden partner pack | 8.98 | 2.11 / 2.45 | 31.58 | 40 | 71.3% |
| SiTU derivative | 20.54 | 16.85 / 11.25 | 61.20 | 78 | 44.1% |
| Input partner pack | 17.28 | 9.47 / 7.03 | 34.59 | 40 | 70.0% |

The four preparation kernels account for 58.46 µs, or 40% of the 145.14 µs backward span. Adding the activation derivative takes this to 79.01 µs. Two weight-gradient GEMMs also reported local-memory traffic, 26,624 and 46,368 local sectors. These observations favor testing reuse of packed gradient layouts and the derivative outputs before another round of GEMM tile changes. They do not establish DRAM saturation. The earlier [direct layout screen](../layout_trials/README.md) showed that simply rereading dY in each layout was insufficient.

## Reproduction

Use the current checkout. The [reverse patch](before_joint.patch) restores the preceding runtime sources for older source audits in a scratch copy.

```bash
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_static_finish "$out/jreg0.json" 1 6 0 5 --selection joint
python -m benchmarks.probe_situ_partner_tile "$out/search.json" 1 6 5 0 3 --first-hit
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.probe_situ_static_finish "$out/jreg1.json" 1 6 5 0 --selection joint --reverse
python -m pytest -q tests/test_situ_overlap.py tests/test_nvfp4_goal.py tests/test_situ_step.py tests/test_situ_square.py tests/test_eden_banks.py
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/jtrace" python -m benchmarks.profile_situ_h128 "$out/jplans.json" 1 0 5 6 --joint-scatter
python -m benchmarks.report_situ_mx "$out/jtrace.sqlite" "$out/jtrace.json"
ncu --profile-from-start off --cache-control none --clock-control none --replay-mode application --graph-profiling node --metrics gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum -o "$out/jncu" python -m benchmarks.profile_situ_h128 "$out/unused.json" 0 --joint-counters
ncu --import "$out/jncu.ncu-rep" --page raw --csv --print-units base > "$out/raw.csv"
python -m benchmarks.score_nvfp4_goal
```
