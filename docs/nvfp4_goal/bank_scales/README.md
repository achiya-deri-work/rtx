# H128 expert preparation with one fewer reduction

**Dynamic square scales, HOME RTX 5090, 2026-12-24.** The new option removes one reduction launch. Each call still reads current BF16 inputs and both current BF16 weight banks. The FP32 outer factors, both packed orientations, 16 × 16 scale grids, 4/6 choice, equalization and stochastic backward keep their existing definitions.

## Registered comparisons

The E36 forward improved by 1.0–1.7% over the previous dynamic NVFP4 implementation. E32 at 8K tokens improved by 1.4–2.0%. On those two shapes all 16 forward timing groups favored block maxima. At 4K the E32 gain varied from 0.5 to 3.2% across cards. E64 and E128 were close to a tie. All five shapes remain below the 1.35× forward target against MXFP8. The separate [fixed scaling result](../e36/README.md) stays outside this scorecard.

| Experts × slots | Tokens | GPU | F vs old NV | F wins | F+B vs old NV | F vs MX | B vs MX | F+B vs MX |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 × 512 | 4096 | 0 | 1.0318 | 4/4 | 1.0118 | 1.1237 | 1.0043 | 1.0462 |
| 32 × 1024 | 8192 | 0 | 1.0144 | 4/4 | 1.0015 | 1.2422 | 1.1953 | 1.2113 |
| 36 × 1280 | 7680 | 0 | 1.0098 | 4/4 | 1.0056 | 1.3328 | 1.6587 | 1.5498 |
| 64 × 512 | 4096 | 0 | 1.0001 | 2/4 | 1.0020 | 1.1909 | 1.8161 | 1.5752 |
| 128 × 256 | 8192 | 0 | 0.9980 | 1/4 | 0.9980 | 1.0559 | 1.9287 | 1.5452 |
| 32 × 512 | 4096 | 1 | 1.0047 | 4/4 | 0.9961 | 1.1119 | 0.9954 | 1.0385 |
| 32 × 1024 | 8192 | 1 | 1.0203 | 4/4 | 1.0020 | 1.2331 | 1.2308 | 1.2318 |
| 36 × 1280 | 7680 | 1 | 1.0171 | 4/4 | 1.0078 | 1.3451 | 1.6902 | 1.5804 |
| 64 × 512 | 4096 | 1 | 1.0072 | 3/4 | 1.0031 | 1.2074 | 1.8585 | 1.6067 |
| 128 × 256 | 8192 | 1 | 1.0034 | 4/4 | 1.0018 | 1.0656 | 1.9800 | 1.5769 |

[GPU 0](blockreg0.json) · [GPU 1](blockreg1.json) · [Timing groups and percentiles](../scorecard.csv) · [Remaining gaps](../coverage.csv)

## How it works

The [original overlap](../overlap/README.md) packs one bank in parallel with scanning X and the other bank. It writes one FP32 partial per warp for a second reduction launch. The [new kernel](../../../rtx/kernels/situ_overlap.py) initializes both pending maxima during the first reduction. On the mixed grid, 16 warps in each scanning CTA reduce a group of token rows or weight chunks to one value. One lane publishes the result with an unsigned global maximum. The launch boundary guarantees completion before the second pack and scatter read their factors. No block waits for another block.

The factors are nonnegative. Clamping below at 1e−20 and multiplying by a positive constant preserve order, including round-to-nearest ties. The maximum of those factors therefore gives the same result as scaling the maximum for finite inputs. Bit order agrees with unsigned integer order on nonnegative FP32. The banks have independent destinations. The atomic changes no summation order. The first bank retains a partial array. At E36 this saves 4 × (7,680 + 1,728) = 37,632 temporary bytes. This small workspace reduction does not establish a change in peak model VRAM.

## What we tried

* [Table on GPU 0](tab0.json) and [GPU 1](tab1.json). A per-bank table covered the 2,048 BF16 magnitude codes ending at each live maximum. Two decoded E4M3 scales and their reciprocals were fetched together per square. Preparation on E128 slowed by about 2% and E32 at 4K slowed by 10–13%.
* [Register pairs on GPU 0](scpair0.json) and [GPU 1](scpair1.json). Packing the two E4M3 candidates in one instruction and reconstructing their normal FP32 exponents gave little change. Switching the inner FP4 decode to BF16 also gave no consistent gain.
* [Static reductions on GPU 0](stfa0.json) and [GPU 1](stfa1.json). Specializing the final reductions to the known partial counts and varying gate loop unroll left E36 at 1.331× and 1.339× MXFP8 forward.
* [One update per warp or CTA on GPU 0](redc0.json) and [GPU 1](redc1.json). E36 preparation took 22.58 → 20.61 µs and 22.53 → 20.48 µs with one update per CTA. One update per warp took 24.61 and 22.96 µs. The isolated screens use warm CUDA Graph loops. They omit the projections and token reduction.
* The [E36 prototype on GPU 0](redclayer0.json) and [GPU 1](redclayer1.json) kept the original gate unroll. The full forward gained 1.8% and 1.4% over the existing NVFP4 implementation. [Other shapes on GPU 0](lockcta0.json) and [GPU 1](lockcta1.json) confirmed the benefit at E32 with 8K tokens. At 4K the same E32 prototype gained 1.9% and lost 0.5%. Only the block-level approach went into the experimental schedules. The registered implementation shares the existing first reduction and equalization code and shrinks the scratch allocation.

## Measurement boundaries

Full-layer runs use the same locked plans as the [original comparisons](../overlap/or0.json), with the block reduction as the only candidate change. Both arms start with BF16 weights, use a fixed shuffled balanced permutation, and include preparation, scatter, both expert projections, activation and output reduction. Backward includes all four gradients. MXFP8 uses MXFP8 products for both phases. Router, shared path, optimizer and compilation are outside timing.

Every timed pair uses ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. Each letter averages twelve forward and backward replays. Ratios use the reciprocal median of the four candidate/control time ratios. The top level of each JSON compares against MXFP8. Inside `incumbent` the arm labeled `mx` is the existing dynamic NVFP4 control. Capture and comparison order reverse on the second GPU. The reference screens record cosine similarity and relative L2 error. Three fresh draws change X, both weights, routing weights and dY. Forward, all four gradients and the final CUDA RNG state must exactly match the original NVFP4 path on each draw. These are operator equivalence checks. They do not measure learning quality.

## Profiling and tuning

[Nsight Systems on GPU 1](blocktrace.json) · [Captured plans and reference checks](blocktrace_configs.json). Twelve replays per phase and arm. The trace confirms one fewer kernel in every forward. Median replay spans include gaps between kernels. Per-kernel medians need not sum to the span. Use the unprofiled comparisons above for performance decisions.

| Experts × slots | Previous forward µs | Block maximum forward µs | First scan µs | First reduction µs | Mixed grid µs | Final pack µs | Scatter µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 × 512 | 46.54 | 44.99 | 5.50 | 0.70 | 7.81 | 3.04 | 3.84 |
| 32 × 1024 | 71.65 | 70.18 | 6.24 | 0.70 | 9.62 | 3.10 | 6.82 |
| 36 × 1280 | 118.66 | 117.63 | 9.23 | 0.90 | 14.11 | 4.56 | 12.51 |
| 64 × 512 | 143.41 | 144.54 | 23.25 | 1.26 | 27.30 | 9.26 | 11.52 |
| 128 × 256 | 175.07 | 171.70 | 17.41 | 1.25 | 52.82 | 27.07 | 11.39 |

The [expert tuner](../../../rtx/autotune/situ_experts.py) accepts `gate_cta` and `down_cta` alongside the old schedules. These require dynamic square H128 weights, a full input scatter and a late token scan. From 1,024 slots per expert onward, the first eight trials include the original overlap order and its block maximum variant. Fixed weight scaling keeps its old search. Dynamic square-weight tuning advances to revision 21.

[Five cold searches on GPU 0](blocktune.json) each checked eight candidates. E36 and E32 at 8K both selected `gate_cta`. The three shorter pools kept the original scan in the eight-trial search. The cache reproduced each selection and the search preserved the CUDA RNG state.

## Reproduction

Run from the repo root on idle HOME 5090s with Torch 2.15.0+cu132 and CuTe DSL 4.9. Give each process a fresh output path.

```bash
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_bank_table "$out/tab0.json" 1 3 6 0 5
python -m benchmarks.probe_situ_scale_pair "$out/scpair0.json" 1 3 6 0 5
python -m benchmarks.probe_situ_static_finish "$out/stfa0.json" 1 0
python -m benchmarks.probe_situ_static_finish "$out/redc0.json" 1 3 6 0 5 --bytes
python -m benchmarks.probe_situ_static_finish "$out/redclayer0.json" 1 --atomic
python -m benchmarks.probe_situ_static_finish "$out/lockcta0.json" 0 3 6 5 --selection cta4
python -m benchmarks.probe_situ_static_finish "$out/blockreg0.json" 1 0 5 3 6 --selection registered
python -m benchmarks.probe_situ_partner_tile "$out/blocktune.json" 1 0 5 3 6 --first-hit
python -m pytest -q tests/test_situ_overlap.py tests/test_situ_square.py tests/test_mxfp8_situ.py tests/test_situ_publish.py tests/test_nvfp4_goal.py tests/test_eden_banks.py
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.probe_situ_bank_table "$out/tab1.json" 5 0 6 3 1
python -m benchmarks.probe_situ_scale_pair "$out/scpair1.json" 5 0 6 3 1
python -m benchmarks.probe_situ_static_finish "$out/stfa1.json" 1 5 --reverse
python -m benchmarks.probe_situ_static_finish "$out/redc1.json" 5 0 6 3 1 --bytes
python -m benchmarks.probe_situ_static_finish "$out/redclayer1.json" 1 --atomic --reverse
python -m benchmarks.probe_situ_static_finish "$out/lockcta1.json" 5 6 3 0 --selection cta4 --reverse
python -m benchmarks.probe_situ_static_finish "$out/blockreg1.json" 1 0 5 3 6 --selection registered --reverse
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/blocktrace" python -m benchmarks.profile_situ_h128 "$out/blocktrace_configs.json" 1 0 5 3 6 --block-max
python -m benchmarks.report_situ_mx "$out/blocktrace.sqlite" "$out/blocktrace.json"
```
