# D512 O projection at 4,096 tokens with a smaller packing kernel

[Paired medians and tails](paired.csv) · [CUDA graph nodes](nodes.csv) · [Search medians](screens.csv) · [Previous schedules](../README.md)

**Keep the experimental schedule out of public dispatch.** Both HOME RTX 5090s selected the same fresh NVFP4 schedule. It narrowly missed 1.35× MXFP8 forward with eight distinct projections and missed by more with one. Backward cleared 1.20× in every group. No additional work moved from backward to forward.

## Independent training projection replays

| GPU | Distinct calls per graph | F vs MXFP8 | B vs MXFP8 | F+B vs MXFP8 | F vs previous NVFP4 |
|---|---:|---:|---:|---:|---:|
| [0](bitdepth0.json) | 1 | 1.280× | 1.411× | 1.373× | 1.000× |
| [1](bitdepth1.json) | 1 | 1.248× | 1.523× | 1.455× | 1.035× |
| 0 | 8 | 1.342× | 1.673× | 1.589× | 1.002× |
| 1 | 8 | 1.346× | 1.657× | 1.579× | 1.009× |

Each ratio comes from its own direct comparison. The compiled graphs contain the projection and its gradients, excluding the optimizer and surrounding model. The previous NVFP4 schedule used four producer warps and eight pack warps, with stripe two on GPU 0 and one on GPU 1. Both NVFP4 arms used the same two-stage K128 cooperative TMA mainloop, fixed outer factors, BF16 saves, dW-first 64×64 weight gradient and cooperative dX. The dynamic MXFP8 reference used training plan 1. Inputs and weights begin as BF16 and are packed on every call.

Each comparison warmed up and then ran ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. GPU 1 reversed the assignments. Each sample averaged 12 forward and backward replays. The speedup is the reciprocal of the median of the four candidate/control time ratios, each using within-group medians. The CSV reports per-call p50, p95 and p99 across 16 samples per arm. No forward group against MXFP8 reached 1.35×. Seven of eight groups at depth eight favored the new forward over the previous NVFP4 forward. The single-call comparison varied substantially between groups.

## What changed

The D512 packer uses shifts and masks for addresses and paired BF16 maxima and E4M3 conversions. Both candidate scales retain the original lower bound. The reciprocal approximation can flush subnormals because the scale lies between 2⁻¹⁶ and 3.5. Both refinement FMAs remain. E2M1 times E4M3 times a power of two is exact in FP32 here, allowing an explicit FMA for each reconstruction error. The best schedule used six packing warps per CTA, two producer warps allocated alongside eight math warps and stripe two. Only one warp issues TMA loads. The partial producer group uses static registers. Six pack warps divide all 9,216 warps for this specific shape. Other geometries need a divisibility check or a tail path.

The first screen varied 18 arithmetic and packing schedules. The second compared 60 combinations including pack width, CTA size and stripe. The final 15 combinations varied the packer register limit and CTA size. Each screen also included both original controls. The screen reused buffers for eight calls in one graph, with 24 measured randomized rounds of 16 replays after four warmups. The final six-warp packer used 40 registers. With ptxas directive override, limits of 32 and 36 produced 32 and 35 registers with zero local bytes. Neither improved the fastest uncapped median on either board. For six warps the uncapped, 32 and 36 times in µs were 5.904, 5.920, 5.951 on GPU 0 and 5.664, 5.752, 5.776 on GPU 1.

All screened schedules matched packed operands, scales, outer factors and output bytes across six input draws. Independent replay checked finite outputs and derivatives, identical NVFP4 Y, dX, dW and the same RNG advancement with seeds 811–814. The separate packing test covers both streams and every nonnegative finite BF16 magnitude in a signed test pattern.

## Where the packing gain went

Nsight Systems captured 64 forward calls per arm and depth. At depth one the pack median fell 128 ns on each board. From first pack start to last GEMM end per projection, median duration fell 64 ns and 96 ns. The median gap before the next graph grew by 64 ns and 96 ns. At depth eight the pack-to-GEMM span fell 128 ns and 96 ns. The previous and compact kernels overlapped packing and GEMM setup. A negative gap in the [node summary](nodes.csv) measures that overlap. Medians are computed independently. Instrumentation and graph boundaries affect these intervals, so use the unprofiled paired runs for qualification.

## Reproduction

Use the repository environment with PyTorch 2.15.0+cu132 and CuTe DSL 4.9.0. Set PYTHONPATH to the repository root. Use a new output directory and run once for each GPU index i. Keep profiler files outside the checkout.

```bash
export CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8
rev=()
if [ "$i" = 1 ]; then rev=(--reverse); fi
python -P -m benchmarks.probe_projection_bits "$out/bits$i.json" --stripe "$((2-i))"
python -P -m benchmarks.probe_projection_compact "$out/compact$i.json"
mkdir -p "$out/regcode$i"
CUTE_DSL_KEEP=ptx,cubin CUTE_DSL_DUMP_DIR="$out/regcode$i" \
  python -P -m benchmarks.probe_projection_register_cap "$out/regcap$i.json"
python -P -m benchmarks.compare_projection_compact "$out/bitdepth$i.json" "${rev[@]}"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
  -o "$out/bittrace$i" python -P -m benchmarks.trace_projection_compact \
  "$out/bittrace$i.json" "${rev[@]}"
python -P -m benchmarks.trace_projection_compact "$out/bittrace$i.json" --export
```

Use `cuobjdump -res-usage` on the generated Bits and Capped cubins to check register allocation. After both boards finish, run `python -P -m benchmarks.report_projection_compact --root "$out"`. The audit expects the same winning schedule. If a new screen selects another candidate, pass that choice explicitly to the comparison and adapt the trace and audit before using those results.
