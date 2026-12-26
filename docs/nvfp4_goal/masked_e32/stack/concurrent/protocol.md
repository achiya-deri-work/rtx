# Concurrent E32 forward protocol

Use the [per-sample study](../../per_sample/protocol.md) environment and TinyStories data. One process owns each HOME RTX 5090. GPU 0 runs AdamW. GPU 1 runs Muon plus AdamW. Each model has six bidirectional D512 blocks, QK RMSNorm, FP32 RoPE tables, BF16 attention, an H512 shared SiTU and four H128 experts selected from 32. Each update has 16 × 512 tokens. Five FP32 Sinkhorn iterations operate within each sequence. Quota balancing and repair use the entire pool. Each expert receives 1,024 rows. Both precision paths keep the [previous backward schedules](../products/README.md).

The [harness](../../../../../benchmarks/e32_route_overlap.py) compiles full graphs and captures updates. It uses the same registered kernels for shared SiTU. The concurrent path keeps the shared forward state in fresh buffers and attaches its derivative after constructing the routed branch. This preserves the order of backward calls and random draws. The detached hard decision runs on the side stream. Its scores and output IDs stay live through the join. The current stream owns the shared activations. All quota and finite checks remain enabled. Hard assignment uses its own warmed routing plan per owner and stream.

- The original NVFP4 schedule emits shared token codes from the routed scatter. That scatter depends on assignment. Concurrent NVFP4 instead packs token codes together with both shared weights. Concurrent MXFP8 uses its existing gate and projection.
- The suffix `side` submits hard routing before shared compute. The suffix `first` submits shared compute first. Both fork from the same dependency. The `banks` schedules additionally move the routed square weight packs into the concurrent region, then scatter after the join.
- The suffix `count` substitutes [CuTe integer histograms](../../../../../rtx/kernels/routing_counts.py) for the original scatter-add in both the initial assignment and final capacity check. The block histogram uses shared int32 bins with an int64 global sum. Items zero uses one block per expert and ballot reductions, with no inter-block reduction. These kernels require complete tiles. Internal expert indices range from 0 through 31. A value outside that range contributes to no bin, so a full pool cannot pass the final equal-capacity check.
- The standalone counter sweep includes output initialization and uses 16 samples of eight replays of 32 requests each. Shapes are 4K, 8K and 16K tokens. The original scatter timings in that sweep include eager kernels captured directly. Full compiled model timings decide adoption.

Each training arm checks the first 12 updates and four groups of four 32-update windows. Projecting the multi-arm order onto any pair gives ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement. Gaps are four seconds. The reversed comparison also reverses graph creation. Wall timing includes clipping, the optimizer and metric readback. Compilation, validation and gaps are excluded. Incremental peak memory is sensitive to setup order. Training loss, accuracy and gradient norms must match the archived history for each precision. Validation, RNG and optimizer state must match the corresponding live control at updates 12, 140, 268, 396 and 524.

The profile replays updates 13–24 in a separate process. The forward span sums all six intervals from the first Sinkhorn row launch through the last expert kernel, including intervening gaps. Product overlap sums intersections with named router kernels. Time in gaps between router kernels gets no overlap credit. The count column splits simultaneous busy time equally and excludes output initialization. The backward preparation column covers named operand preparation, stochastic rounding, reductions and SiTU derivative kernels across projections and both types of expert. The product column includes PingPong GEMMs, hidden products and fused gate kernels. Neither column is an estimate of time recoverable by deleting one kernel.

## Reproduction

Run one copy per board with `i` set to its physical index. Use separate fresh output directories or noncolliding per-board filenames under the same `b` directory. Preserve both baseline files in the referenced products directory. The `plans` section describes the pre-existing module settings. For example the shared input option remains configured as `codes`. The arm name records the override executed by the study.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
export CUDA_VISIBLE_DEVICES="$i"
python -P -m benchmarks.probe_routing_counts "$b/ecount$i.json"
python -P -m benchmarks.e32_route_overlap "$i" "$b/eroutes$i.json" \
    mx nv mx_side nv_side mx_first nv_first nv_banks_first nv_banks
python -P -m benchmarks.e32_route_overlap "$i" "$b/ecombine$i.json" \
    mx nv mx_side_count nv_side_count --count-tile 512 2 --reverse
python -P -m benchmarks.e32_route_overlap "$i" "$b/erepeat$i.json" \
    mx nv mx_side_count nv_side_count --count-tile 512 2
trace=(nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite)
"${trace[@]}" -o "$b/prod$i" python -P -m benchmarks.trace_e32_saves "$i" "$b/prod$i.json" mx half
"${trace[@]}" -o "$b/etrace$i" python -P -m benchmarks.e32_route_overlap "$i" "$b/etrace$i.json" \
    mx_side_count nv_side_count --count-tile 512 2 --trace
python -P -m pytest -q tests/test_routing_counts.py tests/test_situ_down_parallel.py
```

For the joint report, arrange the two boards' JSON and SQLite files in a single new directory. Use the following commands once with that directory assigned to `b`. The report checks timing groups and archived histories before writing the CSVs.

```bash
ln -s "$PWD/docs/nvfp4_goal/masked_e32/stack/products" "$b/../products"
python -P -m benchmarks.report_e32_route_overlap "$b" --raw "$b"
```

The archived JSON supports recomputing [full updates](updates.csv) without profiler databases. Omit `--raw` to skip regenerating [kernel spans](profile.csv).
