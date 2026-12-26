# NVFP4 scheduling experiments on HOME

These are standalone training layer measurements on the two RTX 5090s. Read [the measurement protocol](README.md#method) and [per-arm latencies](scorecard.csv) alongside the ratios. Speedups use MXFP8 / NVFP4 for the indicated phase. All changes are opt-in. These screens use different numerical estimators between precisions. None of the timings demonstrate loss equivalence.

## H128 routed experts

The square weight pack now writes the down projection by output panel, then expert, with each 128-row scale tile following its data. Backward keeps the original transpose. Each grouped GEMM writes a BF16 scratch panel, which the next kernel consumes on the same stream. A warp handles 128 output features and accumulates the weighted routes in FP32 in their original order. Each result goes straight to its final strided slice. The next GEMM can reuse the scratch allocation. No new atomics or ordering across CTAs.

For E64, capacity 1024, k8, D1024, the expanded BF16 matrix shrinks from 128 MiB to 32 MiB of scratch. The [new trace](panel_nodes.json) shows 87.3 µs for the four GEMMs plus four reductions, compared with 154.1 µs for the single pair in the [original trace](moe_nodes.json). Whole forward spans are 237.3 and 306.1 µs respectively. Both traces use fixed outer scales. The newer trace also uses input scatter, so the full difference includes both changes. The smaller E32 at 4K went the opposite way, from 11.5 to 15.3 µs for the projection and reduction alone. No DRAM counter measurement is implied by these times.

| Tokens | E × C | k | D | Panel | Fixed, full F | Fixed, panel F / B | Dynamic, panel F / B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 32 × 512 | 4 | 512 | 256 | 0.987 | Slower in trace | — |
| 4096 | 64 × 512 | 8 | 1024 | 512 | 1.198 | 1.237 / 1.738 | — |
| 7680 | 36 × 1280 | 6 | 768 | 384 | 1.245 | 1.296 / 1.604 | — |
| 8192 | 32 × 1024 | 4 | 512 | 256 | 1.183 | 1.145 / 1.159 | — |
| 8192 | 64 × 1024 | 8 | 1024 | 256 | 1.249 | 1.609 / 1.986 | 1.477 / 1.984 |
| 8192 | 128 × 256 | 4 | 768 | 384 | 1.155 | 1.158 / 1.833 | — |
| 12288 | 36 × 2048 | 6 | 768 | 256 | 1.272 | 1.633 / 1.820 | 1.584 / 1.820 |
| 32768 | 32 × 4096 | 4 | 512 | 128 | 1.279 | 1.708 / 1.743 | 1.684 / 1.745 |

[Full](combined.json), [panels](panels.json) and [dynamic panels](panels_dynamic.json) each compare to the selected MXFP8 control. These are separate comparisons. Backward did not change. Every dynamic case shown cleared 1.35× in both directions in all four groups. The dynamic rerun focused on the largest three expansions. There is no pass claim on the remaining shapes.

The grouped training tuner keeps numerical policy fixed. It compares a cache-sized panel and full width above 64 MiB of expanded BF16, and offers half-width on suitable 32–64 MiB problems. Smaller shapes retain the single projection. Panel width is independent of the dX panel choice. Fixed outer scales remain a separate experiment because they alter the clipping range.

### Allocation check

[Live PyTorch allocations](storage.json), MiB above the same layer's warmed baseline with inputs already allocated, dynamic weight factors, fullgraph compilation and no CUDA graph capture. Backward peaks include forward saves and returned gradients. The run compares identical NVFP4 outputs and gradients under matched draws. Panels reduce forward scratch. Backward can still determine the complete training peak. These are single-layer allocations, excluding allocator reserves and any external workspace.

| Tokens × D | Peak MX F / B | Peak NV full F / B | Peak NV panel F / B |
|---|---:|---:|---:|
| 8192 × 1024 | 299.2 / 639.5 | 246.5 / 248.8 | 155.0 / 248.8 |
| 12288 × 768 | 265.7 / 538.3 | 221.7 / 235.8 | 152.1 / 236.4 |
| 32768 × 512 | 361.2 / 706.2 | 305.4 / 295.4 | 210.5 / 295.4 |
| 4096 × 512 | 50.6 / 102.1 | 41.1 / 43.2 | 34.8 / 44.7 |

## Dense SiTU

A 32 × 128 derivative tile feeds both gradients. Lanes keep a 16-value row fragment and stage an independently signed copy for the token-axis transform. The joint upstream pack also derives both operands from the same BF16 input tile. This reduces duplicate reads and preserves independent signs and scale-rounding draws. Both options use 16-point rotations. The shorter rotation itself changes the estimator relative to RHT128.

| Tokens × D × H | Original RHT16 B | Paired B | Paired + joint dY F / B |
|---|---:|---:|---:|
| 2048 × 768 × 256 | 0.833 | 0.875 | 0.845 / 0.910 |
| 4096 × 512 × 1280 | 1.148 | 1.152 | 1.710 / 1.179 |
| 8192 × 768 × 1536 | 1.252 | 1.348 | 1.800 / 1.378 |

[Original](rht16.json), [paired derivative](densepair.json), [both changes](densedual.json). The 1.348 result misses 1.35. With both changes D768 backward reached 1.3755–1.3834 across four groups. Pass rotation_size=16 and batch_draws=True to tune_situ_eden to search these variants. Pass rotation_size=16 alongside the returned schedule to situ_eden. The default search remains RHT128.

On the [second RTX 5090](densedual_confirm.json), D768 measured 1.793× forward and 1.375× backward. The [updated profile](dual_nodes.json) covers both D512 and D768 with the two new kernels. Kernel timings come from instrumented replays, separate from the confirmation.

### Joined dense backward packs

The opt-in RHT16 tuner now offers `adjoint_path="paired_join"`. The dY kernel
also produces partial maxima for both orientations. A small reduction finishes
them. Each projection then packs its two backward partners together, preserving
separate signs and rounding draws. The gate/up partner keeps its native packing.
If only some gradients are requested the derivative uses the original paired
path. The new tuning bundle selects these dependencies together and keeps the
old schedule available. The short-rotation search cache revision is 12.

| Tokens × D × H | GPU 0 F / B vs MXFP8 | GPU 1 F / B vs MXFP8 | GPU 0 joint vs prior NVFP4 |
|---|---:|---:|---:|
| 2048 × 768 × 256 | 0.850 / 1.015 | 0.842 / 1.044 | 1.094 |
| 4096 × 512 × 1280 | 1.698 / 1.254 | 1.717 / 1.273 | 1.049 |
| 8192 × 768 × 1536 | 1.791 / 1.441 | 1.794 / 1.435 | 1.028 |

The 8K case clears both gates in all eight groups. The 4K backward still
needs roughly 6–8 µs less latency on the measured boards. The 2K joint
step remains slightly slower than MXFP8. No additional shape qualifies.
The old-NVFP4 comparisons flagged variation above 2% in the absolute
samples of one arm per shape, but each of the four within-group ratios
favored the new path. These comparisons include the new packing tiles.

The MXFP8 controls use the previously selected plans from the original
three-way screen. This comparison tests incremental improvements using those
controls. No fresh equal-budget search was performed. Each arm includes
all packing, actual CUDA graph replay, and all three gradients. Two fresh
input and dY draws per shape matched the prior NVFP4 schedule exactly,
including RNG advancement, on both boards. Seven gradient subsets also
matched in eager tests with two outstanding forwards. These checks cover
the tested shapes and random draws only.

[GPU 0 timings and direct comparisons](densejoin.json) ·
[GPU 1 timings](densejoin_confirm.json) · [All per-phase groups](scorecard.csv)

Run from the repo root on a dedicated GPU. The optional `--direct` flag
adds the earlier NVFP4 control using the GPU benchmarking skill's
`paired_bench.py` on PYTHONPATH. Both runs use four paired groups with
4-second gaps and 12 replays per sample.

```bash
python -m benchmarks.compare_situ_joined /tmp/joined.json 1 0 2
python -m benchmarks.compare_situ_joined /tmp/joined-confirm.json 2 1 0
```

## QKV and output projections

[Joint gradient pack](projdual.json) with the existing fixed forward scaling. Both projections include weight and input packing and compute both gradients. MXFP8 uses its default training configuration. Use the second comparison below when assessing the speed target.

| Tokens × D | QKV F / B | O F / B |
|---|---:|---:|
| 4096 × 512 | 1.438 / 0.974 | 0.987 / 0.912 |
| 8192 × 768 | 1.619 / 1.314 | 1.588 / 1.167 |
| 8192 × 1024 | 1.728 / 1.543 | 1.634 / 1.240 |

On the [other board](projdual_confirm.json) QKV D768 reached 1.645 / 1.314 and O D1024 reached 1.692 / 1.260. O D768 again missed backward at 1.169 despite reaching 1.647 forward.

### Four schedules per arm

[Selected training schedules, raw timings, numerical comparisons and capture times](projtuned.json). Four full schedules per arm were screened twice, reversing order for the second pass. Choose the minimum total time for a complete training plan and measure on separate paired graph replays. The budget equalizes number of candidates and screening replays. Compilation times differ. This is a bounded search.

| Tokens × D | QKV F / B | O F / B |
|---|---:|---:|
| 4096 × 512 | 1.466 / 0.959 | 1.107 / 0.865 |
| 8192 × 768 | 1.530 / 1.247 | 1.562 / 1.124 |
| 8192 × 1024 | 1.730 / 1.412 | 1.619 / 1.184 |

The strongest MXFP8 plan on all six shapes used vectorized quad quantization with two backward streams and 64-bit forward loads. The strongest NVFP4 plans all used the joint dY pack. K128 won in five cases, with K256 for D1024 QKV. D1024 O backward is **below** the target in every group after tuning MXFP8. Both larger QKV cases clear the two gates. Four schedules leave many options unexplored, especially for GQA and short sequences.

## Checks

The [expert tests](../../tests/test_mxfp8_situ.py) compare outputs and all four gradients with identical random draws for dynamic and fixed weights. The [dense tests](../../tests/test_situ_eden.py) cover the paired derivative against a separate oracle, aligned and shifted BF16 inputs to the dual pack, exact scale and payload comparisons, compiled gradients on changed inputs, RNG advancement, and tuning resume. Neither test substitutes for matched learning runs.

## Reproduction

Use one idle device per process. Indices select the shapes defined by the benchmark. The panel files above concatenate the per-width lists within each scaling policy.

```bash
base=docs/nvfp4_goal
out=$(mktemp -d)
python -m benchmarks.profile_situ_mx "$base/moe.json" "$out/p256.json" 2 4 0 --scatter --down-panel 256
python -m benchmarks.profile_situ_mx "$base/moe.json" "$out/p128.json" 7 --scatter --down-panel 128
python -m benchmarks.profile_situ_mx "$base/moe.json" "$out/p384.json" 1 3 --scatter --down-panel 384
python -m benchmarks.profile_situ_mx "$base/moe.json" "$out/p512.json" 6 --scatter --down-panel 512
python -m benchmarks.profile_situ_mx "$base/moe.json" "$out/dyn256.json" 2 4 --scatter --down-panel 256 --dynamic
python -m benchmarks.profile_situ_mx "$base/moe.json" "$out/dyn128.json" 7 --scatter --down-panel 128 --dynamic
python -m benchmarks.profile_situ_mx "$base/dense.json" "$out/densepair.json" 2 1 0 --paired
python -m benchmarks.profile_situ_mx "$base/dense.json" "$out/densedual.json" 2 1 0 --paired --joint-dy
python -m benchmarks.compare_eden_projection "$out/projdual.json" --packing fixed --joint-dy --indices 1 5 0 2 3 4
python -m benchmarks.tune_eden_projection "$out/ptq.json" 0 4 2
python -m benchmarks.tune_eden_projection "$out/pto.json" 1 5 3
python -m benchmarks.profile_situ_storage "$out/storage.json"
```
