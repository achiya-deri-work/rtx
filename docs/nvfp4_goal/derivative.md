# SiTU derivative loads and expert packing order

These are three independent comparisons. All use dynamic scales from current BF16 inputs and weights, MS-EDEN backward with RHT16 and the [existing paired protocol](README.md#method). The prior NVFP4 and proposed NVFP4 arms agree exactly for outputs, gradients and RNG advance on two fresh graph replays per case. The speed ratios against MXFP8 use different arithmetic. They measure performance only.

## Dense derivative

The [joined trace](joinedtrace_nodes.json) and [configurations](joinedtrace.json) show 26.56 µs in the derivative out of a 110.11 µs backward span at 4096 × 512 × 1280. The hidden gradient and saved BF16 gate/up pairs use the same physical 8 × 8 layout. One lane needs 16 pairs and 16 FP32 gradients. Each group of eight is contiguous. The second group has a different tile offset.

The new `adjoint_path="paired_wide"` reads each eight-value group with an aligned 256-bit load. It vectorizes sign reads, splits the transpose banks used by adjacent lanes and unrolls both halves of the transpose. Both orientations still consume the same FP32 derivatives. A saved view aligned to 16 bytes uses the original 128-bit reads when it cannot use 256-bit reads. The RHT16 tuner exposes a `wide` bundle, with cache revision 13. Older `paired_join` plans still work.

| Tokens × D × H | GPU 0 F / B vs MXFP8 | GPU 1 F / B vs MXFP8 | GPU 0 joint vs paired_join |
|---|---:|---:|---:|
| 2048 × 768 × 256 | 0.842 / 1.017 | 0.821 / 1.055 | 0.999 |
| 4096 × 512 × 1280 | 1.692 / 1.326 | 1.712 / 1.336 | 1.030 |
| 8192 × 768 × 1536 | 1.796 / 1.473 | 1.783 / 1.477 | 1.017 |

[GPU 0](densewide.json) and [GPU 1](densewide_confirm.json). The 4K backward median latencies were 102.37 and 97.78 µs against 135.65 and 130.60 µs. At those MXFP8 medians the remaining gaps are 1.88 and 1.04 µs. All eight 4K groups miss. The direct joint comparison on 4K improved in all groups, with a timing variation warning in the harness. The 8K direct gain is smaller than the 2% practical threshold.

The isolated derivative probe holds its input pointers fixed. In the original warm replay the L2 hit rate was 99.91%, yet long scoreboard waits accounted for 3 of 9.1 average warp cycles between issued instructions. The 4K CUDA-event screen fell from 28.68 to 22.54 µs with the new layout. The 32-row CTA beat both 16 and 64 rows. A warp-local 16 × 32 exchange saved shared memory but cost at least 31 µs against 21.37 on the other board. No such warp-local variant is exposed. Follow-up tests of ten dW, dX and transpose tile changes found no improvement on that shape.

## Routed H128

The [dynamic-scale trace](expfront_nodes.json) and [configurations](expfront.json) use input scatter. E128 uses a 384-column panel. E32, E36 and E64 use full width for profiling. The following comparisons use the panel widths in the tables.

| Experts × capacity | k | D | Down panel | Wide F / B vs MXFP8 |
|---|---:|---:|---:|---:|
| 32 × 1024 | 4 | 512 | Full | 1.134 / 1.164 |
| 36 × 1280 | 6 | 768 | 384 | 1.265 / 1.635 |
| 64 × 1024 | 8 | 1024 | 256 | 1.486 / 2.008 |

[GPU 1 records](expertwide.json). The direct full-layer comparison against the previous paired NVFP4 derivative was within 2% on all three shapes. Only E32 won all four direct groups. The routed tuner keeps this as a candidate on H128 with hidden route gradients and RHT16. No default changed.

### Weight packing order

E128 spent 66.10 of 199.76 µs finding dynamic maxima, another 50.99 µs packing weights in two layouts and 16.77 µs scattering tokens. Its two down projection panels together cost just 20.94 µs of GEMM time. The peak scan already walks the weights in reverse. Packing gate/up, then down, then scattering tokens shortens the reuse distance for the beginning of the gate/up weight matrix. It preserves the full scan, independent scale factors and both backward layouts. Cache residency is a hypothesis. The timing experiment directly measures the change in launch order.

| Experts × capacity | k | D | Panel | Forward vs prior NVFP4 | Joint vs prior NVFP4 | GPU 0 F / B vs MXFP8 | GPU 1 F / B vs MXFP8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 36 × 1280 | 6 | 768 | 384 | 1.000 | 0.997 | 1.242 / 1.561 | — |
| 64 × 1024 | 8 | 1024 | 256 | 1.072 | 1.018 | 1.553 / 1.990 | 1.555 / 1.977 |
| 128 × 256 | 4 | 768 | 384 | 1.040 | 1.020 | 0.959 / 1.807 | 0.966 / 1.820 |

[Direct forward comparison](pack_order_forward.json), [training and MXFP8 comparison](expertorder.json), [second GPU](expertorder_confirm.json). The forward-only prototype uses 24 replays per observation, then the integrated schedule uses 12 for joint and MXFP8 comparisons. E64 and E128 win in all four direct groups on forward and on joint latency. The joint changes are below the practical 2% threshold before rounding. E36 is flat. The tuner tries `weights_first=True` alongside the corresponding input-first schedule only for eligible full balanced scatter. H128 hidden RHT16 search revision is 14.

E128 needs to get from about 196 µs to 139 µs on GPU 0 to meet the forward target. Removing just the two down GEMMs cannot do it. The next candidate is to supply exact weight maxima from the same weight version at cast or update time. Charge the producer to the full step. Treat freezing and reuse in inference separately. Replacing dynamic scaling with a fixed factor would need a separate numerical comparison.

## Weight reuse

[Supplied weight data](weight_reuse.json). This diagnostic compares dynamic NVFP4 to the identical NVFP4 recipe with either two current FP32 factors or both packed weight orientations supplied outside the timed region. All arms compute the input factors and gradients. The weights stay constant for this test. This is a ceiling for this implementation, with no allowance for producing the data.

| Experts | Factor-only F / joint vs dynamic | Both layouts F / joint vs dynamic | Layout payload per layer |
|---|---:|---:|---:|
| 36 | 1.032 / 1.009 | 1.210 / 1.060 | 11.39 MiB |
| 64 | 1.050 / 1.017 | 1.338 / 1.098 | 27.00 MiB |
| 128 | 1.159 / 1.063 | 2.112 / 1.273 | 40.50 MiB |

For E128, removing the weight scan only brings forward down from 195 to 169 µs. The scan and subsequent pack share data in cache. Counting the entire scan duration as recoverable would overstate the benefit. With both weight layouts already present the measured forward is 92 µs, giving roughly 47 µs of room for refresh at the earlier 139 µs target. Backward slows from 241 to 250 µs. The storage column counts weight data and scales in both orientations. It does not measure peak allocator overhead.

[Including refresh](weight_refresh.json). A separate graph scans BF16 weights for current maxima, extracts both factors and emits both square layouts. Each interval starts with a refresh. The input scan runs on every forward. The graph uses the same weight storage, and correctness replays overwrite both weight banks before refreshing. Each timing observation includes exactly 12 complete layer forward/backward passes with fresh stochastic draws. One refresh is charged every 1, 2 or 4 passes. Graph launches and refresh are timed. The optimizer, gradient accumulation additions, router and other layers remain outside. Timings compare to the existing dynamic NVFP4 implementation. The MXFP8 comparison needs its own equivalent reuse schedule before any qualification.

| Experts | Every pass F / joint | Every 2 passes F / joint | Every 4 passes F / joint |
|---|---:|---:|---:|
| E64 on GPU 1 | 0.979 / 0.991 | 1.126 / 1.038 | 1.230 / 1.068 |
| E128 on GPU 0 | 0.982 / 0.972 | 1.340 / 1.103 | 1.645 / 1.184 |

E128 reaches 118.6 µs per forward with four uses per refresh. Repacking each pass loses on both cases. The meaningful next comparison is accumulation with a versioned pack shared by microbatches of the same optimizer step. Changes to either weight invalidate the pack. No runtime cache is installed by this diagnostic.

## Matched counters

The single-kernel replay with 1,280 CTAs on GPU 1 used the same current sources for both switches. Clocks were unlocked. Use the uninstrumented comparisons above to judge speed. The [counter extract](derivative_counters.json) records frequencies and cycle counts.

| Metric | Paired | Paired wide |
|---|---:|---:|
| Elapsed cycles | 73,351 | 59,824 |
| Warp cycles per issued instruction | 8.67 | 6.99 |
| Busy issue slots | 55.34% | 66.35% |
| Achieved occupancy | 44.64% | 43.95% |
| L2 hit rate | 99.71% | 100.00% |
| Local and shared spill requests | 0 | 0 |

The dominant reported stall moved from waiting on a memory dependency to an eligible warp waiting to issue. Both variants fit three CTAs per SM by shared memory. These are warm-cache kernel counters. The full layer also touches the other activations, random draws and GEMM outputs.

## Reproduction

Use one idle SM120 GPU per invocation. The optional `--direct` runs the extra comparison against the previous NVFP4 plan and requires the gpu-benchmarking skill's `paired_bench.py` on PYTHONPATH. Omitting it still runs the exact replay checks and the four groups against MXFP8.

```bash
out=$(mktemp -d)
python -m benchmarks.compare_situ_joined "$out/densewide.json" 1 2 0 --wide
python -m benchmarks.compare_situ_joined "$out/expertwide.json" 0 1 2 --experts
python -m benchmarks.compare_situ_joined "$out/expertorder.json" 2 3 1 --weights-first
python -m benchmarks.score_nvfp4_goal "$out"
python -m benchmarks.probe_situ_weight_reuse "$out/reuse.json" 3 2 1
python -m benchmarks.probe_situ_weight_reuse "$out/refresh.json" 3 2 --refresh 1 2 4
for kind in dense moe; do
    ids="1 0"
    if [ "$kind" = moe ]; then ids="1 3 0 2"; fi
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$out/$kind" python -m benchmarks.profile_situ_frontier "$kind" "$out/$kind-configs.json" $ids
    python -m benchmarks.report_situ_mx "$out/$kind.sqlite" "$out/$kind-nodes.json"
done
for variant in "" "--wide"; do
    ncu --profile-from-start off --clock-control none --cache-control none --launch-count 1 --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --section InstructionStats -o "$out/derivative$variant" python -m benchmarks.profile_situ_frontier derivative $variant
done
```
