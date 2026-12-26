# D512 output projection at 4,096 tokens

[Paired timings](paired.csv) · [Search ranks](screens.csv) · [Nsight Systems](nodes.csv) · [Phase markers](boundary.csv) · [Graph comparisons](joint.csv)

**Eight independent training projections cleared 1.35× forward on both RTX 5090s in two sessions. Single-call forward is still open.** Eight calls used distinct activations, weights, gradient inputs and results. In both regimes each call packs fresh BF16 X and W, retains BF16 references for backward and produces a BF16 result. The controls use dynamic MXFP8 plan 1 and the [compact NVFP4 path](../compact/README.md). The measurements cover the projection alone.

## Training comparisons

The selector ranked forward time with backward between calls. The repeat pinned the same eight-call winner at both depths and reversed the original comparison order on each card. Rows give ratios of MXFP8 to NVFP4 time. The count is the number of four groups meeting 1.35× forward.

| Run | GPU | Calls | Forward | Passes | Backward | F+B |
|---|---:|---:|---:|---:|---:|---:|
| Selected | 0 | 1 | 1.276× | 0 | 1.407× | 1.380× |
| Selected | 1 | 1 | 1.293× | 0 | 1.458× | 1.418× |
| Repeat | 0 | 1 | 1.264× | 0 | 1.408× | 1.373× |
| Repeat | 1 | 1 | 1.218× | 0 | 1.544× | 1.452× |
| Selected | 0 | 8 | 1.373× | 4 | 1.680× | 1.603× |
| Selected | 1 | 8 | 1.355× | 2 | 1.662× | 1.586× |
| Repeat | 0 | 8 | 1.373× | 4 | 1.680× | 1.603× |
| Repeat | 1 | 8 | 1.356× | 4 | 1.670× | 1.592× |

Both eight-call searches selected 12 packing warps, native E2M1 to BF16 pair conversion, a packed BF16 residual, two K128 input stages, stripe two, two reserved producer warps and [four independent 64×64 TMA stores](../slots/README.md). At one call GPU 0 selected the compact arithmetic with 12 warps and two reusable output slots. GPU 1 selected the eight-call configuration. All NVFP4 schedules fixed dW-first 64×64 and cooperative dX. Every one of these 32 backward groups cleared 1.20×.

**Keep compact as the simpler control.** In direct eight-call pairs the new schedule was 1.008× and 0.995× compact, then 1.008× and 1.005× in the repeat. Holding the 12-warp geometry and four stores fixed and changing only the fit arithmetic yielded 0.9997× and 1.0014×. Holding packing fixed and changing only the stores yielded 0.9980× and 0.9997×. The search found a competitive schedule but provides little evidence that either change alone merits another runtime variant. The benchmark leaves runtime selection unchanged.

## What happens between graphs

Median forward-only durations in µs over 64 calls per arm from [GPU 0](bfpatrace0.csv) and [GPU 1](bfpatrace1.csv). Span runs from the first packing instruction interval through GEMM completion. The gap runs from that completion to the next packing launch on the GPU. Period measures start to start. Each column is reduced separately.

| GPU | One call | Pack | GEMM | Span | Gap | Period |
|---|---|---:|---:|---:|---:|---:|
| 0 | MXFP8 | 2.080 | 5.984 | 8.320 | 1.920 | 10.240 |
| 0 | NVFP4 compact | 1.952 | 4.320 | 5.728 | 2.496 | 8.192 |
| 0 | NVFP4 selected at eight | 1.920 | 4.320 | 5.632 | 2.560 | 8.192 |
| 1 | MXFP8 | 1.984 | 5.728 | 8.000 | 2.272 | 10.240 |
| 1 | NVFP4 compact | 1.856 | 4.160 | 5.472 | 2.720 | 8.192 |
| 1 | NVFP4 selected at eight | 1.856 | 4.128 | 5.408 | 2.784 | 8.192 |

The selected kernel used 32 registers per packing thread versus 40 for compact. It cut the median pack-to-end span by 96 and 64 ns. The next graph still started at the same median interval on each card. With eight calls the internal gap was only 288 ns. The NVFP4 GEMM overlaps pack completion, so adding the two kernel durations overcounts the span.

The isolated span ratio reached 1.48× on both cards. Start-to-start measured 1.25× under tracing. The trace cannot identify a driver mechanism or guarantee an interval. Without profiling, a separate forward-only test over 128 replays per sample measured 1.253× on GPU 0 and 1.657× on GPU 1. Neither the best isolated result nor a ratio of kernel spans is a training pass.

## Effect of grouping one forward and its backward

The [direct unmarked comparisons](joint.csv) use the same fixed NVFP4 schedule, dynamic MXFP8, distinct fullgraph compilations per precision and the same source tensors. For each precision the only change is whether CUDA captures the call and its two derivatives together. Each measurement contains 48 complete forward and backward replays with timing events outside the batch. The same-precision comparisons reset the CUDA generator to the same state before each arm. Ratios vs MXFP8 come from their own direct pairs.

| GPU | NVFP4 split → joint, µs | NVFP4 gain | MXFP8 split → joint, µs | MXFP8 gain | Split NV / MX | Joint NV / MX |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 30.722 → 27.415 | 1.120× | 45.062 → 43.021 | 1.048× | 1.466× | 1.565× |
| 1 | 27.367 → 26.681 | 1.025× | 43.108 → 41.039 | 1.050× | 1.562× | 1.536× |

All eight NVFP4 groups favored one capture. The benefit varies between boards, and the relative speedup against MXFP8 fell on GPU 1 because MXFP8 also benefited. This is a useful change for a caller replaying isolated phases. A training step already captured as one graph has no such boundary to eliminate.

The separate [marker check](boundary.csv) records the phase split with CUDA events either outside each graph or inside the joint graph. A warm replay precedes each measured replay, and the current stream synchronizes only after both phases. For split and inside records use the actual event pairs in the JSON field `phase_ms`. The outer interval includes warm replays and synchronization. The third record measures unmarked joint time directly. Internal markers yielded 1.207× and 1.211× forward. They perturb graph execution. The marked intervals cannot be added to predict unmarked throughput.

## Arithmetic and checks

The scale comparison still minimizes FP32 squared error over two directions per group of 16 channels, with fixed outer factors 2⁻⁷ for X and 2⁻¹⁰ for W. The selected packer uses the SM120 instruction `cvt.rn.bf16x2.e2m1x2` and computes two residuals with one BF16 pair FMA. Both residuals expand to FP32 before squaring and accumulating in the original order. The GEMM uses NVFP4 with FP32 accumulation as before.

For finite BF16 inputs, an E2M1 value times the scaled E4M3 factor fits exactly in BF16. When the reconstruction is nonzero and the scales differ, its magnitude is within a factor of two of the input. The widest relative boundary is rounding 0.25 to 0.5. That threshold times either scale is BF16-representable, and the refined FP32 reciprocal cannot move the preceding BF16 value across it. The lower scale clamp can only reduce normalized magnitudes. The upper clamp can exceed the factor-of-two bound for a saturated E2M1 6 only above 12 times the maximum scale, where both fits already share the same saturated scale and payload. Thus for distinct candidates the subtraction is exact by Sterbenz's lemma. A zero reconstruction leaves the BF16 input unchanged. For identical candidates, the comparison cannot change the output bytes.

The [GPU tests](../../../../../../tests/test_projection_bf16.py) cover both streams, every finite nonnegative BF16 magnitude with signed patterns, random exponents and values adjacent to quantization boundaries. The 50 packing schedules plus two original controls on each card matched packed X and W, scales, outer factors and output bytes over six draws. The 60 compiled schedules per card checked new inputs, output, dX, dW and RNG against the compact control. The [boundary check](../../../../../../benchmarks/check_projection_boundary.py) verifies all three capture modes against each other in each precision. The retained graph set for the compiled search peaked at 4.56 GiB on each board and took 12.4–12.6 seconds including setup. It is a development screen.

## Reproduction

Use PyTorch 2.15.0+cu132, CuTe DSL 4.9.0 and Nsight Systems 2025.6.3 from the checkout root. Put the GPU benchmarking skill's scripts directory on `PYTHONPATH` for `paired_bench`. Use an empty directory for `out`. The training comparisons warm up and use ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups and 12 adjacent replays per sample. Ratios are reciprocals of median group latency ratios. Each group has four samples per arm. The CSV tables report pooled per-call medians and tails.

```bash
export PYTHONPATH="$PWD:$HOME/.codex/skills/gpu-benchmarking/scripts"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES="$i"
  rev=()
  other=(--reverse)
  if [ "$i" = 1 ]; then rev=(--reverse); other=(); fi
  python -P -m benchmarks.probe_projection_bf16 "$out/bfpascr$i.json"
  python -P -m benchmarks.compare_projection_bf16 "$out/bfpacomp$i.json" "${rev[@]}"
  python -P -m benchmarks.compare_projection_bf16 "$out/bfpafinal$i.json" --screen "$out/bfpacomp$i.json" "${other[@]}"
  python -P -m benchmarks.check_projection_bf16 "$out/bfparep$i.json" "${rev[@]}"
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    -o "$out/bfpatrace$i" python -P -m benchmarks.trace_projection_bf16 "$out/bfpatrace$i.json" "${rev[@]}"
  python -P -m benchmarks.trace_projection_bf16 "$out/bfpatrace$i.json" --export
  python -P -m benchmarks.check_projection_boundary "$out/bfpabound$i.json" "${rev[@]}"
  python -P -m benchmarks.compare_projection_boundary "$out/bfpajoint$i.json" "${rev[@]}"
done
```

Run `python -P -m benchmarks.report_projection_bf16` to regenerate the tables from the archive. The report checks that the archived eight-call winner is the fixed schedule used in the follow-up. A new screen with another winner would need its own fixed comparisons.
