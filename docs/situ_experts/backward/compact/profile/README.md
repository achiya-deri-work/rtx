# Where the 252M SiTU decoder spends its update

On one RTX 5090, **127.6k → 304.6k tokens/s** with the same routed NVFP4
recipe. Two benchmark controls account for the gain. The first batches
expert parameters for AdamW. The second uses parallel kernels already
available in the router. After both changes, NVFP4 delivers **1.051×**
the throughput of the fused MXFP8 backward control.

The controls are opt-in experiments. The packed bank changes parameter
identity, checkpoint layout and the clipping reduction. The router can
change discrete assignments near ties. These runs measure speed and
short-run health. The [earlier learning study](../README.md#decoder-learning)
used the original layout and router.

## Paired wall time

| Comparison | Arm | Tokens/s | Median ms | p95 ms | p99 ms |
|---|---|---:|---:|---:|---:|
| [Layout and routing](pair_compare.json) | NV original | 127,579 | 64.21 | 65.34 | 65.43 |
| | NV both changes | 304,620 | 26.89 | 27.35 | 27.42 |
| [Routed precision](pair_both.json) | MX both changes | 289,310 | 28.32 | 29.17 | 29.51 |
| | NV both changes | 304,681 | 26.89 | 27.94 | 28.18 |

The first pair gives 2.381× (four group ratios 2.380, 2.399, 2.382,
2.375). The second gives 1.051× (1.044, 1.048, 1.055, 1.054).
The [earlier pair](../paired_large.json) with both original controls gave
1.015×. The roughly 1 ms saved in routed backward now takes a larger
share of the update.

GPU 0, Torch 2.15.0+cu132, CuTe DSL 4.9. Each arm warmed up for 10 updates
and trained for 80 more. Each sample covers five synchronized-wall-time
updates. The percentiles describe 16 sample averages per arm, so tail
estimates have limited resolution. Group order was ABBABAAB, BAABABBA,
BAABABBA, ABBABAAB with four seconds between groups. Speedup is the
reciprocal of the median group B/A latency ratio. Inputs were GPU resident.
Compilation, evaluation and checkpointing were excluded. Both pairs have
identical initial parameter byte hashes and training token hashes to the
earlier pair. Both restore each arm's CUDA RNG state between samples.

Six layers, D768, 128 H128 experts, top-4, 256 slots per expert, one H768
shared SiTU expert. A single routing pool covers 16 × 512 byte targets.
The rest of the decoder uses BF16 projections, QK normalization, RoPE,
causal Torch SDPA and fused Torch AdamW with FP32 masters and moments.
Fullgraph compilation uses static shapes and disables Inductor graph replay.
MX uses NVFP4 power-of-two forward scaling with fused MXFP8 backward.
NV uses square 4/6 weights, hidden route gradients and RHT16 MS-EDEN.
The shared branch stays fixed. This comparison includes the routed forward
scaling difference.

## Isolating the two changes

GPU 1, 20 individual updates after 10 warmups, CUDA events without Nsight.
Medians in ms. The last four phases together include master gradient
creation, global norm clipping, AdamW and copying updated weights back.
The phase boundaries include time waiting for CPU submissions.

| NV configuration | Forward | Backward | Update after backward | Total | p95 | p99 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Original](t_hidden.json) | 28.18 | 12.84 | 22.40 | 63.64 | 65.78 | 66.13 | 6.165 |
| [Parallel router](parallel.json) | 13.65 | 9.91 | 24.35 | 47.90 | 48.24 | 48.27 | 6.156 |
| [Packed banks](flat.json) | 20.92 | 12.87 | 8.61 | 42.38 | 42.79 | 42.81 | 6.166 |
| [Both](both.json) | 8.41 | 9.49 | 8.62 | 26.51 | 26.84 | 27.21 | 6.163 |

**Parameter handling.** The 2,304 logical expert weights already share 12
allocations. The diagnostic exposes each allocation as one trainable bank
before compilation. Across the decoder that turns 2,396 parameter tensors
into 104. Gradient cast and weight copy each fall from 2,384 kernels to 92.
The other 12 parameters are FP32. AdamW kernel time alone barely changes
(4.72 → 4.63 ms). Clipping kernels also stay near 2 ms. The host does much
less work preparing and launching the update. The forward event also includes
clearing gradients and entering the compiled model. The time saved there
does not imply faster forward GEMMs.

**Routing.** Existing warp rows, 32 column shards in both directions,
native wide QB, CuTe metadata and cached 256-thread quotas with early exit.
FP32 affinities, five Sinkhorn iterations, five QB iterations and the
64-round repair budget stay fixed. The reductions change rounding. Even
the initial loss differs (5.76976 vs 5.77192). At step 90 the last
five-step mean loss in the first comparison was 1.6166 vs 1.6393. Neither
result qualifies convergence. Repeat matched seeds before promotion.

**Standalone MX pause.** The [first](t_fused_mx.json) and [repeat](mxrepeat.json)
runs had one 908–953 ms backward at update 18. A [40-sample diagnostic](mxgc.json)
on GPU 0 recorded 893 ms of generation-2 Python garbage collection over
that same update. Its other backward events were 14.27–14.33 ms. The
interleaved results retain all samples and had no comparable stall.

## GPU execution by component

Mean ms per update over three steady Nsight Systems steps per case.
Original traces used GPU 0 and diagnostic traces used GPU 1. Use the
same-GPU comparisons above for speedups. The rows below describe work
on the GPU. They exclude gaps. Small differences can reflect clocks,
fusion and data-dependent repair iterations.

| Component | MX original | NV original | MX both | NV both |
|---|---:|---:|---:|---:|
| Sinkhorn forward + backward | 8.03 | 8.00 | 1.22 | 1.21 |
| QB | 3.92 | 3.92 | 0.72 | 0.72 |
| Repair | 8.49 | 7.95 | 2.34 | 2.25 |
| Affinity and metadata | 1.14 | 1.14 | 0.92 | 0.93 |
| Attention projections, layout, QK norm and RoPE | 4.68 | 4.74 | 4.59 | 4.52 |
| Flash attention | 1.16 | 1.15 | 1.10 | 1.10 |
| Routed forward | 1.15 | 1.22 | 1.13 | 1.20 |
| Routed backward | 2.61 | 1.52 | 2.63 | 1.49 |
| Shared expert | 1.84 | 1.84 | 1.79 | 1.79 |
| Residual and norm | 1.56 | 1.47 | 1.50 | 1.41 |
| Head and embedding | 0.49 | 0.49 | 0.48 | 0.48 |
| Gradient casts, clip, AdamW, weight copy | 12.47 | 12.44 | 8.55 | 8.55 |
| Other copies and fills | 0.22 | 0.22 | 0.14 | 0.13 |
| **Union of GPU activity** | **47.75** | **46.08** | **27.10** | **25.79** |
| Profiled event total including gaps | 73.64 | 72.23 | 28.58 | 28.06 |

[Step breakdown](trace.json) and [all launches grouped by name and geometry](operations.csv).
The report joins GPU activities to NVTX ranges through CUDA runtime
correlation IDs and validates layer boundaries. Overlaps count once, assigned
to the earlier start. Internal gaps exclude phase edges. Late launch time
counts the part of each internal gap before the next launch API starts.
The profiler adds overhead, especially with thousands of submissions.
NV averaged 8,330 → 2,637 kernel executions including conditional graph
nodes. This count differs from the number of CPU launch calls.

Two full-decoder Nsight Compute attempts failed during conditional graph
execution, first a repair assertion and then a crash in cuGraphLaunch.
Both were discarded. [Isolated Sinkhorn counters](transport.csv) use the
same kernels, dimensions and iteration counts on random FP32 inputs.
Default columns launch only 32 CTAs, median occupancy 8.3%, SM throughput
0.75% forward and 0.32% backward. The parallel version launches 256 CTAs
for each partial and apply stage. Counter replay matched each unprofiled
result exactly. Maximum absolute differences between schedules were
1.43e-6 forward and 1.91e-6 backward. Uncontrolled clocks and caches make
these counters diagnostic. No whole-model DRAM claim follows from them.

## Next priorities

1. Preserve logical parameter names, state and optimizer groups while
   batching the uniform AdamW operations. Keep Muon matrix boundaries.
   Validate state-dict round trips, clipping and resumed steps.
2. Qualify the parallel router at E128 with the earlier three-seed training
   recipe, including assignment drift, ties and repair failures. Repair
   still accounts for about 1,368 kernel executions and 2.25 ms per update.
3. Once both controls qualify, attack the remaining 8.55 ms update path
   and 4.52 ms of attention projections and surrounding operations.
   The entire routed backward now costs about 1.49 ms.

## Reproduction

From the repo root with one available RTX 5090 per invocation and the
TinyStories byte file in place, run the following in Bash.

```bash
out=$(mktemp -d)
plan=docs/situ_experts/backward/compact/large_plan.json
for variant in compare both; do
  python -m benchmarks.compare_situ_training "$out/pair_$variant.json" \
    --expert-plan "$plan" --profile-stack "$variant"
done
for arm in hidden fused_mx; do
  python -m benchmarks.profile_situ_training "$arm" "$out/t_$arm.json"
  for prefix in ns opt; do
    flags=()
    if [ "$prefix" = opt ]; then flags=(--flat-adamw --parallel-router); fi
    name="$out/${prefix}_$arm"
    nsys profile -c cudaProfilerApi --capture-range-end=stop \
      --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none \
      --export=sqlite -o "$name" python -m benchmarks.profile_situ_training \
      "$arm" "$name.json" --capture timeline --samples 3 "${flags[@]}"
  done
done
python -m benchmarks.profile_situ_training hidden "$out/flat.json" --flat-adamw
python -m benchmarks.profile_situ_training hidden "$out/parallel.json" --parallel-router
python -m benchmarks.profile_situ_training hidden "$out/both.json" --flat-adamw --parallel-router
python -m benchmarks.profile_situ_training fused_mx "$out/mxgc.json" --samples 40
metrics=$(python -c 'from benchmarks.report_situ_backward import METRICS, EXTRA; print(",".join((METRICS | EXTRA).values()))')
ncu --profile-from-start off --replay-mode kernel --cache-control none \
  --clock-control none --metrics "$metrics" -o "$out/sink" \
  python -m benchmarks.profile_situ_transport
ncu -i "$out/sink.ncu-rep" --csv --page raw --print-units base > "$out/sink.csv"
python -m benchmarks.report_situ_training "$out" "$out"
```
