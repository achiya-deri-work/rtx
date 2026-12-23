# Dense SiTU backward after splitting the smallest grid

See the [shape-specific preparation study](dense_situ_partners.md) for the subsequent partner and gradient GEMM improvements.

Three of the four shapes beat 1.5× MXFP8 backward in all four timing groups on HOME GPU 0. The 4,096-token layer reached 1.32×. Its backward needs to lose another 19.5 µs to reach 143.4 µs at the measured control time.

## Compiled layer on RTX 5090

Times are CUDA-event medians in µs. The control is the same NVFP4 4/6 forward with BF16 hidden, recomputation and MXFP8 backward used in the [previous profile](dense_situ_backward.md). The candidate uses 1×16 4/6, paired RHT-128 and MS-EDEN correction with stochastic E4M3 scale rounding. Both include all layer preparation and GEMMs. The scope excludes norms, optimizer updates and MoE.

| Tokens × input × hidden | Schedule | MXFP8 B | New F | New B | B speedup | Range of group medians | New F+B | F+B speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2,048 × 768 × 256 | strips | 120.83 | 33.68 | 79.87 | 1.513× | 1.503–1.513× | 113.65 | 1.785× |
| 4,096 × 512 × 1,280 | wide | 215.04 | 64.53 | 162.82 | 1.321× | 1.321–1.332× | 228.08 | 1.486× |
| 8,192 × 768 × 1,536 | wide | 579.58 | 151.25 | 367.60 | 1.577× | 1.569–1.578× | 518.69 | 1.731× |
| 8,192 × 1,024 × 2,560 | wide | 1,007.65 | 279.20 | 601.79 | 1.674× | 1.668–1.677× | 881.23 | 1.618× |

A separate interleaved comparison against the previous fused MS-EDEN schedule gave **1.180×, 1.038×, 1.047× and 1.043×** backward speedups in table order. The corresponding F+B gains were 1.137×, 1.025×, 1.032× and 1.029×. Ratios use contemporaneous pairs. Timings differ between pairings. [Raw samples, schedules and numerical checks](dense_situ_adjoint/adjoint.json)

Torch 2.15.0+cu132 and CuTe DSL 4.9. Fullgraph Inductor, separate forward and backward CUDA Graphs, fresh forward for each backward. After warmup each pair ran ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. There were 16 observations per arm. F+B is the median of whole steps. Group ranges describe the observed variation, without a claim of statistical confidence.

## What worked

- **Independent strips.** The smallest grid had only 32 blocks. A ping-pong GEMM writes 2 MiB of FP32 dHidden in the same 8×8 order as the saved BF16 preactivation pairs. Two 1,024-block grids each compute both derivatives, one rotating across hidden channels and the other across tokens. Each block covers 4×128 or 128×4 values. The extra buffer and the two reads are included in layer timing. On the larger shapes, reuse within the original CTA wins. A standalone dual-direction 128×128 pass lost on every shape.
- **Sixteen values per lane.** Four local butterfly stages and three warp shuffles per value perform the same seven-stage transform. A lane owns one correction group. The code retains the original four-value summation subtrees for the squared norm and dot product. Eight and 32 values per lane also worked. Explicit paired FP32 PTX and vector sign loads gave no consistent advantage.
- **Shared-memory layout.** The extra `wide_bank` schedule spreads reads for both rotation directions across banks at 16 values per lane. Matched compiled backward on GPU 1 improved by 1.35%, 1.18% and 0.39% over `wide` on the three larger shapes. The tuner can choose either layout. [Paired measurements](dense_situ_adjoint/bank_panel.json)
- **Partial maxima.** Reducing rounded BF16 scales to one maximum per warp and direction gave the same final maxima. In compiled backward the extra work cost 2.5% and 5.1% on the middle shapes and tied on the widest. This stays outside the tuner.
- **Alternating warp groups.** Overlapping one group's MMA with its peer's epilogue left room for one K128 stage alongside 64 KiB of shared exchange storage. That version took 72, 143, 333 and 556 µs for the adjoint alone, against 27, 48, 123 and 238 µs for the wide fused kernel on GPU 1. Only the isolated benchmark uses the alternating schedule.

[Kernel screens with raw replays](dense_situ_adjoint/screens.json) start with prepared GEMM operands and end at the packed codes and corrected scales. The maxima screen includes final reductions. Each screen uses eight timed batches of 40 graph replays with alternating order. Use the compiled comparison for end-to-end decisions.

## Correctness and tuning

The new paths matched the previous forward and all three gradients elementwise under identical draws on all four panel shapes. The isolated kernels also matched the packed codes and corrected BF16 scales. This is equivalence to the existing quantized algorithm. The [ordinary and outlier checks](dense_situ_adjoint/adjoint.json) against an independent floating-point reference still show quantization error. No new convergence run is included.

The experimental tuner tries strips only when there are fewer derivative tiles than SMs. It searches full forward and backward graphs before compilation, with no change to the default layer schedule. On GPU 1 all [28 trials](dense_situ_adjoint/trials.json) passed. Maximum relative L2 against the tuner's independent schedule was below 0.000018. Each seven-trial search took 11.7–13.9 seconds. The [selected schedules](dense_situ_adjoint/tune.json) use batched draws and joint rounding.

## Compiled replay of tuner choices on HOME GPU 1

The [full replay](dense_situ_adjoint/replay.json) uses a second 5090, with its own interleaved MXFP8 control. It includes all packing and RNG costs. Compare speedups within each row. The two GPUs have different clocks and the selected dY transpose widths also differ from the first panel.

| Tokens × input × hidden | Schedule | dY columns | MXFP8 B µs | New B µs | B speedup | New F+B µs | F+B speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| 2,048 × 768 × 256 | strips | 32 | 116.74 | 77.82 | 1.500× | 109.78 | 1.783× |
| 4,096 × 512 × 1,280 | wide_bank | 32 | 208.90 | 153.57 | 1.360× | 215.57 | 1.529× |
| 8,192 × 768 × 1,536 | wide_bank | 32 | 563.23 | 352.26 | 1.599× | 497.17 | 1.749× |
| 8,192 × 1,024 × 2,560 | wide | 8 | 975.68 | 581.28 | 1.679× | 848.18 | 1.623× |

The smallest shape is borderline at 1.4996–1.5000× across groups. Both long shapes exceeded the backward target in all groups on both GPUs. For 4,096 tokens, 1.5× would require 139.26 µs on GPU 1, leaving 14.31 µs to save. The next candidate is the partner packing and scale finalization path, which took 35.1 µs in the previous profile. Reprofile the tuned graph first.

## Reproduction

Run the following on an idle SM120 GPU in the RTX environment. The first comparison uses fixed schedules. The last one replays the tuner winners.

```sh
python -m pytest -q tests/test_situ_eden.py tests/test_situ_square.py tests/test_situ_ms_eden.py tests/test_pingpong.py tests/test_nvfp4_gate_epilogue.py
for study in split strips wide max ping vec
do
    python -m benchmarks.study_situ_adjoint "$study.json" --study "$study"
done
python -m benchmarks.compare_fused_situ_eden adjoint.json --backward --adjoint
python -m benchmarks.compare_fused_situ_eden bank.json --backward --bank
python -m benchmarks.compare_fused_situ_eden replay.json --backward --plans docs/dense_situ_adjoint/tune.json
```
