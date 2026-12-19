# RTX persistent ping-pong GEMM on SM120

On two RTX 5090s, saved MXFP8 SwiGLU gained 13–18% and 36-expert
BalancedMoE gained 13–17% against fixed RTX controls in forward plus
backward. The smallest NVFP4 regional linear regressed by 3.7% in
throughput. Keep the new schedule as an autotune candidate.

## Implementation and limits

[The kernel](../../rtx/kernels/pingpong.py) adapts NVIDIA's
[CUTLASS 4.9 example](https://github.com/NVIDIA/cutlass/blob/v4.9.0/examples/python/CuTeDSL/cute_ext/blackwell/dense_gemm/sm120_dense_block_scaled_gemm_persistent_pingpong.py)
under the retained BSD license. The runtime uses the installed CuTe DSL
and RTX's operand views. One persistent CTA per available SM traverses
dense or static expert tiles. A producer warp issues TMA loads. Two
128-thread math groups alternate tiles so one can write results while the
other computes. FP32 accumulators feed staged BF16 stores or a
[register GLU epilogue](../../rtx/kernels/pingpong_glu.py) with a shared
maximum across the two halves of each 32-channel scale block. The latter
writes E4M3 and E8M0 directly using RTX's activation and rounding policy.

* [Configurations](../../rtx/configs/pingpong.py) require complete 128 × 128
  output tiles and complete K tiles. MXFP8 uses K128 and either MMA128 or
  row-major scales. NVFP4 uses K128 or K256 with MMA128 scales. Two-column
  swizzling also requires an even number of N tiles.
* NVFP4 supports a scalar, factor pair, block-only or compact regional
  factors. The direct regional path applies X then W to the accumulator.
  Uniform tiles and the fragment path multiply the factors first. With
  non-power-of-two inputs, reordering those multiplies changed 19 out of
  3,145,728 BF16 outputs in the 5 × 4 direct test. Both orders now have
  exact comparisons against their respective RTX controls.
* [Search proposals](../../rtx/autotune/pingpong.py) reuse existing
  configuration types and trial budgets. SM120 linear openings retain the
  original choices below 64 output tiles. Decomposed unsplit MXFP8 dX
  and dW can switch independently of split reductions. Saved-product
  training retains its chosen dW partitioning. The fused GLU requires
  MXFP8 output. Paths needing saved gate/up preactivations, derivative
  recomputation, active-prefix experts, cooperative grids, split K and
  programmatic dependent launch keep their existing implementations.
* An eight-trial in-memory MLP search on 2048 × 768 × 2048 chose ping-pong
  for gate/up and down at 291.1 µs. The fastest other trial took 334.7 µs.
  This used the quick preset with a 120 s time limit, BF16 dW disabled,
  saved MXFP8, two warmups and four samples of four calls. All eight
  completed in 26.6 s. A shorter wall-clock cap can end before the new
  candidate runs. This is a search smoke test, separate from paired timings.

The standalone prequantized SwiGLU forward tuner also selected ping-pong
in three trials at 2048 × 768 × 2048 with MXFP8 output. It measured
35.2 µs versus 50.8 µs for the initial candidate. The forward evaluator
checks an independent PyTorch reference before ranking candidates.

All 24 [schedule checks](../../tests/test_pingpong.py) passed on both
PyTorch 2.14.1 and 2.15.0 with SM120. They include byte comparisons for
SiLU, GELU and ReLU, changed-data graph replay, regional factors and
search coverage. The broader regression runs skipped one MLP reuse
test that needs a recorded tuning sidecar.

## Complete layer measurements

Each row compares a fixed control A to a matched candidate B. Shape is
tokens × model width × output or hidden width. Times are median µs per
forward and backward pair. Speedup is the reciprocal of the median of
four within-group B/A ratios. The range shows the four groups' minimum
and maximum speedup. † marks timing variation, group spread or order
sensitivity under the 2% review rule. [Raw samples and search log](pingpong.json.gz)
include per-group telemetry and flags.

| Workload | Shape | A, µs | B, µs | Speedup | Group range |
|---|---|---:|---:|---:|---:|
| MXFP8 linear | 2048 × 768 × 2048 | 61.21 | 58.28 | 1.049×† | 1.048–1.054 |
| MXFP8 linear | 8192 × 1536 × 4096 | 669.03 | 620.32 | 1.073×† | 1.065–1.090 |
| MXFP8 linear | 16384 × 768 × 2048 | 426.22 | 397.88 | 1.071× | 1.070–1.073 |
| NVFP4 current | 2048 × 768 × 2048 | 60.46 | 60.84 | 0.994×† | 0.991–0.996 |
| NVFP4 current | 8192 × 1536 × 4096 | 605.22 | 568.07 | 1.065× | 1.063–1.066 |
| NVFP4 current | 16384 × 768 × 2048 | 405.98 | 389.24 | 1.043× | 1.041–1.044 |
| NVFP4 regional | 2048 × 768 × 2048 | 59.46 | 61.77 | 0.963×† | 0.960–0.964 |
| NVFP4 regional | 8192 × 1536 × 4096 | 631.90 | 576.60 | 1.095×† | 1.091–1.098 |
| NVFP4 regional | 16384 × 768 × 2048 | 408.19 | 385.46 | 1.059× | 1.058–1.061 |
| Saved MXFP8 SwiGLU | 2048 × 768 × 2048 | 325.19 | 278.69 | 1.167× | 1.165–1.170 |
| Saved MXFP8 SwiGLU | 8192 × 1536 × 4096 | 3281.82 | 2885.20 | 1.131×† | 1.114–1.153 |
| Saved MXFP8 SwiGLU | 16384 × 768 × 2048 | 1794.92 | 1511.48 | 1.184×† | 1.166–1.203 |
| BalancedMoE | 9216 × 768 × 128 | 5004.42 | 4437.90 | 1.128× | 1.126–1.128 |
| BalancedMoE | 3072 × 768 × 384 | 2429.75 | 2070.26 | 1.174× | 1.173–1.174 |
| SwiGLU without gate change | 2048 × 768 × 2048 | 325.78 | 288.25 | 1.131× | 1.127–1.134 |
| SwiGLU without gate change | 8192 × 1536 × 4096 | 3279.97 | 3073.59 | 1.065×† | 1.056–1.081 |
| SwiGLU without gate change | 16384 × 768 × 2048 | 1800.56 | 1615.20 | 1.115×† | 1.099–1.127 |
| MoE without gate change | 9216 × 768 × 128 | 4875.90 | 4378.38 | 1.113× | 1.113–1.114 |
| MoE without gate change | 3072 × 768 × 384 | 2356.76 | 2051.94 | 1.149× | 1.148–1.149 |

Linear controls use materialized MXFP8 or native NVFP4 current or 5 × 4
regional scales, plus decomposed MXFP8 dX and dW. Both arms keep unsplit
linear reductions. SwiGLU uses the first legal saved-product training
seed. BalancedMoE uses 36 experts, top-6, no shared experts, capacities
1536 and 512 respectively, joint backward preparation and quantize-once
input. The final five comparisons keep the original gate/up GEMM on both
sides. These are independent paired runs. The two MoE series used different
cards, so subtracting their times cannot isolate the gate's contribution.

The [benchmark](../../benchmarks/pingpong_layers.py) compiles static full
graphs, captures eight steps per CUDA graph and checks outputs, input
gradients and every parameter gradient at zero tolerance. It repeats the
check after replacing the input and upstream gradient in place. Timing
includes packing, routing where applicable, gradient preparation and
reductions. Compilation, tuning, data loading and optimizer updates are
excluded. The results cover matched layer schedules on synthetic data.
They do not establish convergence, a best-versus-best portfolio speedup,
or performance on other SM120 devices.

## Reproduction

Use CuTe DSL 4.9.0 with the extension compiler. Timings used PyTorch
2.15.0+cu132. Pin one idle card per run. The paired measurements use
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with 4 s between groups,
16 samples per arm and two replays per sample. The recorded runs used
the gpu-benchmarking skill's `paired_bench` on PYTHONPATH. Without that
optional helper the repository harness uses the same orders and gaps,
warms each sample separately and reports µs per step directly.

```bash
export CUDA_VISIBLE_DEVICES=0 CUTE_DSL_USE_EXTENSION_COMPILER=1
python -m pytest -q tests/test_pingpong.py
for kind in mx fp4 region mlp moe; do
    python -m benchmarks.pingpong_layers "$kind" "/tmp/$kind.json" --arm all
done
for kind in mlp moe; do
    python -m benchmarks.pingpong_layers "$kind" "/tmp/$kind-gate.json" --arm gate
done
python -m benchmarks.cute49_pingpong /tmp/mx-kernel.json --native --mx
python -m benchmarks.cute49_pingpong /tmp/fp4-kernel.json --native
```

Use `--quick` only for a single-group check. The native kernel commands
require no external example checkout.
