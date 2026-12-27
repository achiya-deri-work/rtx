# CuTe projection gradients and expert backward on RTX 5090

On 23 December 2026, five compiled training stacks ran faster with the new kernels. Packing and the SwiGLU derivative together now take less time than the four expert GEMMs on all three sparse stacks. **Including the route-weight gradient still puts the total above GEMM time.**

[Original five-model profile](README.md) · [Per-update event samples and paired CUDA graph trials](projection_prep.json) · [Paired driver](../../benchmarks/compare_projection_prep.py)

## Full training updates

| Model | Update ms before → after | Throughput gain | New k tokens/s | Warm peak GiB before → after | Projection dW ms before → after | Paired projection backward |
|---|---:|---:|---:|---:|---:|---:|
| Dense512 | 2.978 → 2.820 | 1.056× | 726.2 | 0.430 → 0.427 | 0.205 → 0.082 | 1.418× |
| Dense1024 | 32.983 → 31.551 | 1.045× | 259.6 | 2.245 → 2.243 | 2.944 → 1.238 | 1.333× |
| Packed MoE512 | 8.986 → 8.480 | 1.060× | 483.0 | 1.083 → 1.094 | 0.544 → 0.167 | 1.667× |
| MoE768 | 58.663 → 56.675 | 1.035× | 542.0 | 9.546 → 9.468 | 2.861 → 1.674 | 1.376× |
| MoE1B | 143.624 → 135.158 | 1.063× | 189.4 | 18.008 → 17.993 | 9.245 → 3.354 | 1.896× |

The dW column sums the traced weight-gradient kernels over all layers, including the final FP32 reduction. The last column measures one complete output projection backward on synthetic inputs, including dO packing, softmax correction and clearing dQ. The attention core and QKV projection are outside that paired measurement.

The CuTe kernel stages BF16 dY with asynchronous copies and decodes MXFP8 O directly into the other shared-memory tile. Four or eight token splits each write FP32 partials into the pending dQ buffer. A fixed reduction rounds to BF16 once, then the existing dO kernel clears dQ before attention uses it. The normal path still covers rectangular projections, unsupported widths, unaligned inputs, small or uneven token counts, and devices outside SM120. Restored O and frozen weights keep their prior paths.

## NVFP4 expert forward and MXFP8 backward

| Model | Pack ms | SwiGLU derivative ms | Route dot ms | Combined prep ms before → after | Four GEMMs ms before → after | New prep / GEMM | Paired expert backward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Packed MoE512 | 0.141 | 0.092 | 0.122 | 0.421 → 0.355 | 0.276 → 0.277 | 1.28× | 1.062× |
| MoE768 | 2.323 | 1.432 | 2.097 | 6.457 → 5.852 | 4.264 → 4.365 | 1.34× | 1.049× |
| MoE1B | 4.642 | 1.864 | 4.023 | 13.222 → 10.529 | 6.965 → 7.211 | 1.46× | 1.245× |

Pack includes gathering X and dY, applying route weights and producing the required MXFP8 orientations. The derivative also packs the gate and up adjoints and the saved product. Route dot computes the FP32 derivative of each route weight using the saved NVFP4 forward result. The broader prep definition matches the original panel. Weight transposition and final token reduction are counted separately in the raw data and included in the paired expert backward.

The new path processes checked slot indices and operand packing in panels of 512, 256 and 128 slots respectively. It processes 32, 12 and 20 experts at a time through the four GEMMs and derivative. Shorter-lived buffers improve reuse on the large stacks. The 512 and 768 cases use eight warps for transposed weights. Dispatch is restricted to the measured full top-4 SwiGLU shapes. Padding, recomputation, SiTU and specialized backward modes retain their original schedules.

A separate experiment shared one token gradient across two or four route dots. The fastest tested four-dot variants raised full expert backward from 1.404 to 1.464 ms on MoE768 and from 1.631 to 1.647 ms on MoE1B. Separating the whole route pass from the following pack cost more than it saved. These screening results motivated retaining the interleaved panels.

## Measurement and checks

- Compared the working tree with main at `f5f2fec` using Torch 2.15.0+cu132 and CuTe DSL 4.9. The original GPU assignment, plan text, shapes, AdamW, fixed seeds and changing synthetic token batches were retained. Each result averages two process medians of 40 timed updates each. The full-step runs are separate sessions. Only the isolated backward comparisons use interleaved A/B timing.
- Timing excludes setup and autotuning. Peak allocation uses the warmed process for each variant. A new source fingerprint can trigger tuning and retain extra allocations during the first process. The optimized runs showed zero allocation growth over the timed replays. The kernel columns use the original phase capping method and are approximate, particularly on the smallest stack.
- In the paired driver A uses the old implementation and B the new path. Each event covers 16 replays after three warmups. The four groups follow `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four seconds between groups. Speedup is the median of the four ratios of group medians. GPU 1 ran the projection comparisons and GPU 0 ran expert comparisons.
- Projection inputs use a single sequence in the isolated comparison. The full stacks retain their original packed boundaries. Both weight gradients stayed within 0.17% relative L2 of FP32 matmul. dO bytes, scales and delta matched exactly and dQ was zero. Expert comparisons used recorded balanced routes with synthetic operands and changed dY on replay. All four gradients matched exactly. The new tests also cover invalid slots and BF16 residual gradients. These short training runs measure execution and replay stability. They do not establish convergence.

Run the [full profile](README.md) first to populate the per-model route files. Then run the following commands from the repository root with the same profile directory.

```bash
python -m benchmarks.compare_projection_prep projection "$root" projection.json
python -m benchmarks.compare_projection_prep experts "$root" experts.json
```
