# Warp-local BF16 stores for D512 O at 4K

**The registered NVFP4 projection reached 1.357–1.360× MXFP8 forward across eight distinct projections. One projection still misses.** Both HOME RTX 5090s selected this schedule on trial four of twelve. It is available in the experimental forward search. Public defaults, backward schedules, weight preparation policy and optimizer recipes are unchanged.

[Paired measurements and tails](paired.csv) · [Screen rankings](screens.csv) · [GPU kernel timings](nodes.csv) · [GPU 0 runtime](runtime0.json) · [GPU 1 runtime](runtime1.json)

## Compiled training replay

Each call packs BF16 X[4096,512] and W[512,512] from scratch, returns BF16 Y and retains the BF16 references. The MXFP8 comparison uses dynamic plan 1. The NVFP4 control is the two-stage, fully unrolled cooperative TMA schedule with stripe two. Both NVFP4 paths run 64×64 dW first and cooperative dX. The eight-call graphs use eight distinct sets of weights, activations, incoming gradients and results. Measurements exclude other layers and the optimizer.

| GPU | Calls | MXFP8 F µs | NVFP4 F µs | F vs MX | Groups ≥1.35× | B vs MX | F+B vs MX | F vs cooperative NV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 10.028 | 7.803 | 1.294× | 0/4 | 1.418× | 1.396× | 1.018× |
| 1 | 1 | 9.859 | 8.209 | 1.230× | 0/4 | 1.512× | 1.443× | 1.005× |
| 0 | 8 | 9.577 | 7.058 | 1.360× | 4/4 | 1.684× | 1.603× | 1.015× |
| 1 | 8 | 9.245 | 6.810 | 1.357× | 4/4 | 1.665× | 1.588× | 1.016× |

Each speed uses the reciprocal median of four within-group latency ratios. The two NVFP4 comparisons use their own direct pairs. Times are pooled medians per call and can give different ratios. All eight groups at depth eight favored the warp store over the cooperative NVFP4 pipeline. The single-call comparison against that pipeline was mixed and both pooled NVFP4 control medians were slightly faster. The forward & backward speed is measured over the same replay pair including its boundary. Every backward group against MXFP8 cleared 1.20×. The backward kernels are identical between the NVFP4 schedules.

## What changed

The [kernel](../../../../../../rtx/kernels/projection_warp.py) uses the [native 4/6 encoder](../native/README.md) with twelve packing warps. All 9,216 pack warps are covered exactly. The dependent GEMM uses 128 independent 128×128 tiles with two K128 input stages and eight math warps. Of the other two warps only one issues TMA. Static registers avoid changing register allocations on a partial warp group.

Each math warp owns 32×64 output elements. It converts FP32 accumulators to BF16 after the fixed scale, writes eight disjoint 16×16 panels to warp-private shared memory with stmatrix, and reloads each panel into sixteen aligned 32-byte stores. The exchange uses a warp barrier. It removes the wait for other warps to fill a common TMA output buffer. The [Nsight Systems trace](nodes.csv) shows 168 registers per math thread and 70,672 dynamic shared bytes per CTA, up from 161 and 54,288 for compact. The allocation fits this one-wave shape.

The [screen](../../../../../../benchmarks/probe_projection_warp_out.py) included two controls and 24 combinations of store width, panel count and producer or input stages. Separate depth-one searches chose different schedules. Both depth-eight searches chose a one-panel exchange with 16-value stores. The [fixed comparisons](fixed0.json) on [both boards](fixed1.json) reversed the selection run's order and tested the depth-eight winner at both depths. With packing held fixed, changing only the stores improved depth-eight forward by 1.56% and 2.19%. With stores held fixed, changing the six-warp compact pack to the twelve-warp native pack improved it by 1.60% and 1.98%. These effects come from separate comparisons.

The [portfolio](../../../../../../rtx/configs/projection_pipeline.py) adds that one combination. There is insufficient evidence for adding the entire grid to first-hit search. Only the 4K × 512 × 512 SM120 forward pipeline with at least 128 SMs gets the new cache revision. Use `tune_direct_projection(x, w, objective="forward", prepack=False, pipeline_search=True, max_trials=12, output_dir=cache)` before graph capture. The new trial took about 0.66–0.67 seconds. Immediate lookups repeated zero trials in 2.30–2.35 ms. The isolated tuner and held-out training replays use different working sets.

## What still limits a single call

In 64 forward calls per arm the median interval from pack start through GEMM completion fell from 5.696 to 5.440 µs on GPU 0 and 5.472 to 5.216 µs on GPU 1. The gap before the next graph rose from 2.496 to 2.752 µs and 2.688 to 2.944 µs respectively. Within an eight-call graph the median gap was just 0.288 µs. These traces establish where the time went. They do not identify a driver cause.

A separate forward-only diagnostic with 128 replays per sample measured 1.596× and 1.664× MXFP8. The single-call training comparison alternates forward and backward with phase events. It remains open. Further small packing or epilogue improvements have limited value here unless they also reduce the launch-to-launch interval.

## Checks and reproduction

The compiled screens compared NVFP4 outputs, both derivatives and RNG advancement across changed inputs. The registered comparisons repeated the checks at seeds 811–814. The [packing test](../../../../../../tests/test_projection_bf16.py) includes every nonnegative finite BF16 magnitude in signed patterns. The [pipeline tests](../../../../../../tests/test_projection_pipeline.py) compare stochastic gradients under the same Inductor compilation mode because eager and compiled rounding can draw different values. Both supported Torch versions passed on SM120. Learning quality and whole-model performance were outside this test.

Use the HOME Torch 2.15 cu132 and CuTe DSL 4.9 environment with an empty directory in `out`. Forward and backward pairs warm up, then use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps and 12 replay pairs per sample. Each reported arm has 16 samples. The table generator checks order, ranks, paired ratios and graph identities. The earlier probes used the pre-integration source hashes in their records. The runtime records include the integrated source hashes.

```bash
export PYTHONPATH="$PWD:$HOME/.codex/skills/gpu-benchmarking/scripts"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES="$i"
  rev=()
  other=(--reverse)
  if [ "$i" = 1 ]; then rev=(--reverse); other=(); fi
  python -P -m benchmarks.probe_projection_warp_out "$out/screen$i.json" screen "${rev[@]}"
  python -P -m benchmarks.probe_projection_warp_out "$out/paired$i.json" paired --screen "$out/screen$i.json" "${rev[@]}"
  python -P -m benchmarks.check_projection_warp_out "$out/fixed$i.json" "${other[@]}"
  nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/trace$i" \
    python -P -m benchmarks.check_projection_warp_out "$out/trace$i.json" --trace "${rev[@]}"
  python -P -m benchmarks.check_projection_warp_out "$out/trace$i.json" --export
  previous=()
  if [ "$i" = 1 ]; then
    python -P -m benchmarks.tune_projection_pipeline "$out/tune1.json" --reverse --budget 12
    previous=(--previous "$out/tune1.json")
  fi
  python -P -m benchmarks.compare_projection_warp_out "$out/runtime$i.json" "${rev[@]}" "${previous[@]}"
done
python -P -m benchmarks.report_projection_warp_out --root "$out"
```

## Launch dependency follow-up

The [dependency probe](../../../../../../benchmarks/probe_projection_warp_dependency.py) removes both the native pack trigger and the dependent launch on the warp-local GEMM. The same graph harness checks changed inputs, bitwise outputs, gradients and RNG consumption. The challenger runs only inside the benchmark. Reproduce with `python -P -m benchmarks.probe_projection_warp_dependency "$out/warppdl$i.json"` and add `--reverse` on GPU 1.

| Board | Calls | Serial vs registered forward | Serial vs MXFP8 forward | Registered vs MXFP8 forward |
|---|---:|---:|---:|---:|
| [0](warppdl0.json) | 1 | 0.952× | 1.279× | 1.278× |
| [1](warppdl1.json) | 1 | 0.941× | 1.244× | 1.303× |
| 0 | 8 | 0.953× | 1.309× | 1.371× |
| 1 | 8 | 0.959× | 1.298× | 1.342× |

These are independent pairings. The raw result keys serial, mx and mx_control denote the three table columns in order. Retain the dependent launch. Neither schedule reached the one-call forward target. The depth-eight control dipped below 1.35× on GPU 1 in this repetition.
