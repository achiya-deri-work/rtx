# Scheduling down-weight packing alongside gate/up

The training tuner now tries **parallel_cta** and **parallel_stream** on eligible dynamic H128 square-weight plans. Both pack fresh BF16 weights into NVFP4 in both directions. After publishing the scales and scattering X, the gate/up GEMM can start immediately. Only the following down projection needs the packed down weights, so an independent CUDA stream can pack them during gate/up. Both streams join before down. The streaming variant lowers L2 retention for the BF16 weights.

The [training search](../../../../rtx/autotune/situ_experts.py) keeps the first eight trials, then varies operand preparation, including the [joint and local kernels](../README.md). It times forward plus backward. The same options are available in a focused search with `preparation_base`. Only the eligible cache revision advances to 35. These schedules leave the quantization recipe, backward implementation and untuned defaults unchanged.

## Different ways to run the same work

The [probe](../../../../benchmarks/probe_situ_gate_pack.py) compares seven layouts. The control combines down packing with scatter. The serial variant separates those kernels. Four variants start two streams before or after scatter and vary submission order. The mixed grid assigns separate CTAs in one gate/up launch to independent down-weight tiles. The mixed grid has no cross-CTA data dependency. It stays in the benchmark because it lost to the gate-first stream schedule in every warm comparison.

Median microseconds for the preparation and gate/up portion only, in GPU 0 / GPU 1 order. These exclude the down GEMM. Each warm observation averages 16 replays. Sweep observations time one replay after touching 256 MiB. The E32 4K probe uses gate_stream as a simple control. Its full training comparison below uses the stronger joint_stream.

| H128 workload | Warm control | Warm gate first | Warm mixed grid | Sweep control | Sweep gate first |
|---|---|---|---|---|---|
| E32 D512 k4 4,096 | 32.00 / 30.96 | 30.85 / 29.31 | 32.63 / 30.97 | 45.06 / 45.02 | 45.12 / 44.86 |
| E32 D512 k4 8,192 | 43.01 / 41.07 | 41.09 / 39.09 | 41.22 / 40.96 | 59.39 / 59.39 | 59.46 / 59.46 |
| E36 D768 k6 7,680 | 69.57 / 65.54 | 67.85 / 64.44 | 69.63 / 66.62 | 88.06 / 88.06 | 86.08 / 86.00 |
| E64 D1024 k8 4,096 | 95.92 / 90.48 | 95.15 / 89.40 | 98.54 / 94.44 | 110.59 / 110.58 | 108.51 / 108.51 |
| E128 D768 k4 8,192 | 121.84 / 119.61 | 116.85 / 115.82 | 129.26 / 126.96 | 143.36 / 141.28 | 137.23 / 139.23 |

[Probe GPU 0](gatepack0.json) · [Probe GPU 1](gatepack1.json). Each cell uses 24 observations, with order reversed on alternate rounds. Four changed input sets including tiny and zero weights, different slot permutations and poisoned buffers checked all 17 outputs byte for byte.

## What the tuner selected

Ten fresh 16-trial searches finished in 19.1–21.8 seconds each. All 160 trials passed and ten fresh-process cache hits took 3.5–7.2 ms each with unchanged observation logs. Six choices used overlap. The compiled comparisons below measure the selected plans, including changes to other tuning dimensions. An unchanged control is marked retained. No measurement from a forced alternative is credited to a retained control.

| H128 workload | GPU | Prior | Selected | F vs prior | B vs prior | F+B vs prior | F / B / F+B vs MXFP8 |
|---|---:|---|---|---:|---:|---:|---|
| E32 D512 k4 4,096 | 0 | joint_stream | retained | — | — | — | — |
| E32 D512 k4 4,096 | 1 | joint_stream | local_stream | 0.9941× | 0.9935× | 0.9946× | 1.145 / 1.056 / 1.087× |
| E32 D512 k4 8,192 | 0 | gate_cta | parallel_stream | 1.0051× | 1.0153× | 1.0124× | 1.261 / 1.269 / 1.267× |
| E32 D512 k4 8,192 | 1 | gate_cta | parallel_stream | 1.0103× | 0.9986× | 1.0024× | 1.258 / 1.273 / 1.268× |
| E36 D768 k6 7,680 | 0 | gate_cta | retained | — | — | — | — |
| E36 D768 k6 7,680 | 1 | gate_cta | parallel_cta | 1.0021× | 1.0055× | 1.0047× | 1.398 / 1.747 / 1.632× |
| E64 D1024 k8 4,096 | 0 | gate_stream | gate_stream + paired_wide | 0.9907× | 0.9915× | 0.9919× | 1.259 / 1.861 / 1.631× |
| E64 D1024 k8 4,096 | 1 | gate_stream | parallel_stream | 1.0244× | 1.0077× | 1.0143× | 1.270 / 1.923 / 1.674× |
| E128 D768 k4 8,192 | 0 | gate_stream | parallel_stream | 1.0127× | 1.0023× | 1.0066× | 1.167 / 2.009 / 1.648× |
| E128 D768 k4 8,192 | 1 | gate_stream | parallel_stream | 1.0251× | 0.9986× | 1.0101× | 1.195 / 2.033 / 1.676× |

Only E36 on GPU 1 clears 1.35× in each direction among the changed winners. Every overlap selection improved the median compiled forward and combined times. The smallest individual group ratios among these six selections were 0.997× forward and 0.995× combined against their prior plans. On E128, the weakest forward groups against MXFP8 were 1.162× and 1.179×. A few percent of overlap cannot close that gap. Backward timings can move slightly with cache state and noise even when the backward code stays identical.

Two other very close search wins reversed under compilation. At E64 on GPU 0 the tuner picked a different adjoint with the same gate-first schedule, ahead of parallel_stream by 0.06 µs in the search. E32 4K on GPU 1 picked local_stream ahead of joint_stream by 0.12 µs. Keep the prior reference plans for these two. The untuned public defaults remain unchanged.

[Search 0](search0.json) · [Search 1](search1.json) · [Reload 0](reload0.json) · [Reload 1](reload1.json) · [Preselected pairs 0](gatepair0.json) · [Preselected pairs 1](gatepair1.json) · [Additional winners 0](extras0.json) · [Additional winners 1](extras1.json)

## Reproduce

Both HOME RTX 5090s used Torch 2.15.0+cu132 and CuTe DSL 4.9. The [comparison driver](../../../../benchmarks/compare_situ_gate_pack.py) captures fullgraph compiled expert forward and backward with fresh packing and supplied assignments. It uses the same training seed rewrite on both NVFP4 arms. The MXFP8 control uses all six MXFP8 products. Timings exclude the router, shared expert and optimizer. The FP32 checks and byte comparisons cover output, all four gradients and RNG progression across changed inputs, weights, zero rows and assignments.

Each timing group has four observations per arm and 16 replays per observation. Groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps and reversed labels on GPU 1. Ratios are the reciprocal median of the four candidate/control group median time ratios. The initial pairs fix the backward plan and change only preparation. The additional comparisons use every winner that differed from both initial arms. The [tests](../../../../tests/test_situ_gate_pack.py) check the chosen plans, group orders and ratios.

```bash
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  flags=()
  ids=(3 5 6 1 0)
  if (( i )); then flags=(--reverse); ids=(5 3 1 0 6); fi
  python -P -m benchmarks.probe_situ_gate_pack "$out/gatepack$i.json" "${flags[@]}"
  python -P -m benchmarks.compare_situ_gate_pack "$out/gatepair$i.json" 3 6 1 0 5 "${flags[@]}"
  python -P -m benchmarks.tune_situ_quant_prep "$out/concurrent$i" "${ids[@]}" --full
  python -P -m benchmarks.tune_situ_quant_prep "$out/concurrent$i" "${ids[@]}" --full --reload
  python -P -m benchmarks.compare_situ_gate_pack "$out/extras$i.json" 3 6 1 0 5 --search "$out/concurrent$i/search.json" "${flags[@]}"
done
```
