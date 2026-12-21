# 303M Sequence profile after the backward changes

[Interactive comparison](sparse_sequence_reprofile/index.html) · [166 operation measurements](sparse_sequence_reprofile/operations.csv) · [Samples and launch geometry](sparse_sequence_reprofile/summary.json)

At `ecdd05b`, the 4× model spends 43.94 ms in forward and backward and 10.17 ms in the optimizer. The [matched training run](sparse_sequence_backward.md) sustained **554.39k tokens/s**, or **527.50k** with validation and saves. This profile replays checkpoints at fixed weights. It does not repeat that training run.

## Clean GPU replay

| Measurement | 2× | 4× |
|---|---:|---:|
| Sequences × 512 | 30 | 60 |
| Tokens/update | 15,360 | 30,720 |
| Model, ms | 23.23 | 43.94 |
| Optimizer, ms | 10.82 | 10.17 |
| Update mean ± sample SD, ms | 34.05 ± 0.22 | 54.11 ± 0.11 |
| Minimum / median / p95, ms | 33.69 / 33.96 / 34.40 | 53.78 / 54.13 / 54.25 |
| Replay kTok/s | 451.1 | 567.8 |
| Replay peak allocated / reserved, GiB | 3.71 / 7.36 | 3.84 / 10.51 |
| Earlier update mean, ms | 35.04 | 57.57 |

Each column uses 50 CUDA event samples after warmup with GPU-resident data and excludes the input copy. The two columns use different cards and seeds. Compare each with its own [earlier profile](sparse_sequence_postsave.md). The intervening changes include ordered combine, quota repair, SwiGLU recomputation, inverse packing and the latest backward schedules. Use the [interleaved comparison](sparse_sequence_backward.md#training-graph) to isolate the last three schedules.

## Where the GPU spends time

Ten Nsight Systems updates, ms per update. Concurrent kernels and copies share overlapping time equally. For example, summing Muon kernel durations directly would count 14.26 ms at 4× instead of its overlap-adjusted 9.39 ms.

| Component | 2× forward | 2× backward | 4× forward | 4× backward |
|---|---:|---:|---:|---:|
| Experts, including fused combine and norm | 2.559 | 6.157 | 5.764 | 11.677 |
| Attention, projections and RoPE | 2.227 | 5.967 | 4.474 | 11.454 |
| Router projection and metadata | 0.408 | 0.718 | 0.683 | 1.152 |
| Sinkhorn | 0.378 | 0.584 | 0.634 | 0.880 |
| Quantile balancing | 0.827 | — | 1.352 | — |
| Repair | 1.014 | — | 1.611 | — |
| Separate norms and residuals | 0.156 | 1.149 | 0.453 | 2.586 |
| LM head | 0.106 | 0.225 | 0.196 | 0.600 |
| Gradient copies and metrics | — | 0.086 | — | 0.100 |
| **Total** | **7.676** | **14.886** | **15.167** | **28.448** |

| Other time | 2× | 4× |
|---|---:|---:|
| Model gaps, copies and clears | 0.659 | 0.718 |
| Full Muon | 9.977 | 9.393 |
| Other optimizer work and gaps | 0.999 | 0.987 |
| **Complete trace** | **34.197** | **54.713** |

CuTe accounts for 28.30 / 44.95 ms, RTX Triton 1.21 / 2.24 ms, Inductor Triton 1.13 / 2.45 ms, vendor GEMMs 1.71 / 3.13 ms and ATen CUDA 1.13 / 1.16 ms. The remaining time is CUDA overhead. Trace means differ from the independent event measurements.

## Matched work across kernel boundaries

| 4× region, ms | Earlier | Current |
|---|---:|---:|
| Expert dY/X, route gradient and GLU derivative | 6.266 | 5.654 |
| Four expert backward GEMMs | 4.492 | 4.478 |
| Inverse RoPE, QK normalization and all QKV operand packing | 3.568 | 2.401 |
| MXFP8 attention backward core | 3.468 | 3.034 |
| Combine, residual and next norm | 2.508 | 1.714 |
| Backward pre-attention and pre-router norms with residuals | 2.369 | 2.365 |
| Routing including projection, normalization and balancing | 6.637 | 6.312 |

Seven of the eight combine boundaries include the next RMSNorm. The eighth still has separate kernels. The new QKV row includes 2.051 ms for the fused gradient pack and 0.350 ms for the separate weight and X pack. Counting the fused kernels alone would overstate the gains.

## Memory traffic

| Per update | 2× DRAM read + write, GB | 4× DRAM read + write, GB | 2× / 4× L2, GB |
|---|---:|---:|---:|
| Forward | 2.25 + 4.07 | 6.92 + 8.37 | 23.33 / 45.90 |
| Backward | 10.01 + 7.25 | 21.54 + 13.99 | 49.60 / 97.50 |
| Update | 4.43 + 7.00 | 4.44 + 7.00 | 50.39 / 50.40 |
| **Total** | **35.01** | **62.25** | **123.32 / 193.80** |

At 4×, the earlier profile moved 65.93 GB per update. The largest reductions are 1.46 GB from QKV preparation, 1.22 GB from combine and residual norm, and 0.61 GB from expert preparation. The attention core still moves about 3.08 GB in backward despite taking 0.43 ms less. Moving softmax statistics through shared memory improved the schedule without materially changing off-chip bytes.

At matched token counts the 4× model moves 50.81 GB and two 2× model passes move 47.16 GB. The larger update saves about 11.4 GB of optimizer traffic, leaving a net saving of 7.78 GB per 30,720 tokens. The additional model traffic is concentrated in forward. These comparisons describe the two measured checkpoints.

| 4× operation | ms | DRAM GB | DRAM % | Tensor % | Occupancy % | Issue % |
|---|---:|---:|---:|---:|---:|---:|
| Attention core backward | 3.034 | 3.084 | 58.0 | 34.5 | 16.4 | 25.6 |
| Gather and pack dY and X | 2.453 | 3.383 | 78.0 | 0.0 | 95.2 | 44.4 |
| Inverse RoPE and QKV gradient pack | 2.051 | 3.159 | 87.0 | 0.0 | 97.2 | 57.0 |
| GLU gradient and pack | 1.779 | 2.721 | 87.0 | 0.0 | 64.8 | 31.0 |
| Route weight gradient | 1.422 | 2.379 | 95.5 | 0.0 | 91.8 | 6.7 |
| QKV dW | 1.726 | 0.951 | 34.6 | 58.8 | 10.6 | 8.5 |
| QKV dX | 1.367 | 1.218 | 49.2 | 69.5 | 17.9 | 11.4 |
| Pre-attention norm and residual | 1.397 | 2.105 | 84.8 | 0.0 | 28.8 | 3.8 |
| Pre-router norm and residual | 0.968 | 1.480 | 86.6 | 0.0 | 28.6 | 5.1 |
| Gate/up dX | 1.427 | 2.100 | 84.4 | 62.1 | 18.5 | 13.0 |
| Gate/up dW | 1.353 | 1.793 | 80.4 | 68.9 | 17.9 | 11.7 |
| Reduce dX | 1.011 | 1.678 | 94.1 | 0.0 | 88.4 | 7.0 |
| Down dW | 0.850 | 1.291 | 85.5 | 52.5 | 16.9 | 9.0 |
| Down dX | 0.848 | 1.298 | 86.9 | 53.5 | 18.0 | 10.3 |
| Output dX and pack | 1.346 | 1.663 | 70.0 | 91.5 | 23.8 | 14.9 |
| Attention core forward | 1.147 | 0.642 | 32.1 | 37.8 | 16.1 | 47.6 |
| Combine, residual and next norm | 1.401 | 2.187 | 89.1 | 0.0 | 74.5 | 4.8 |
| QB column quantiles | 0.788 | 0.020 | 1.1 | 0.0 | 48.7 | 7.3 |
| Repair quotas | 0.759 | 0.013 | 0.7 | 0.0 | 27.2 | 3.0 |
| Repair top-k | 0.614 | 0.025 | 1.9 | 0.0 | 87.3 | 60.1 |
| Muon Gram | 1.949 | 1.500 | 25.0 | 69.5 | 21.4 | 10.9 |
| Muon intermediate apply | 2.525 | 2.342 | 32.3 | 77.2 | 28.1 | 12.0 |
| Muon momentum and norm | 2.411 | 3.135 | 50.1 | 0.0 | 17.3 | 2.4 |
| AdamW | 0.368 | 0.538 | 83.4 | 0.0 | 56.7 | 7.4 |

Nsight Compute replayed the first measured update with the recorded repair loops unrolled. Each pass checked the assignment hash, rounds, loss and correct predictions. The report joins 2,140 and 2,200 launches per pass by kernel and launch geometry, accounting for serialized Muon streams. Bytes exclude graph predicates, copies and clears. Delayed writebacks can cross kernel boundaries. The counters describe individual kernels. Time weighting uses the first Systems step, while the ms column averages ten steps. Tensor activity measures active tensor pipe cycles, not a fraction of peak model FLOPs.

## Where to spend the next optimization pass

1. **Expert backward data movement.** At 4×, gathering and packing dY and X, producing the route gradient and differentiating SwiGLU take 5.65 ms and move 8.48 GB. The four backward GEMMs take 4.48 ms. Look for reuse across the four routes of a token before trying a wider launch. Packing reaches 95.2% occupancy. The route gradient reaches 95.5% DRAM utilization and the GLU derivative reaches 87.0%. The [previous route-gradient fusion](sparse_sequence_followup.md) was effectively flat at 4×. A different experiment would compute the four route dots together per token, reuse the upstream gradient and measure the cost of producing the checked index for the packer. Require unchanged FP32 reduction order and compare both kernels together.
2. **MXFP8 attention backward.** This is the largest single model kernel. Tensor pipe activity rose from 29.5% to 34.5% while occupancy stayed near 16.4%. It uses 246 registers per thread and 21,376 bytes of dynamic shared memory. Both batch sizes recorded zero local-memory load and store sectors for this kernel. Test shorter accumulator lifetimes or smaller KV tiles. A smaller tile also increases dQ reduction traffic, so measure the entire backward pass. These counters cannot isolate atomic stalls.
3. **Backward residual and norm traffic.** Pre-attention and pre-router boundaries still cost 2.36 ms and 3.59 GB at 4×. The two main ResidualGrad kernels account for 2.24 ms. The two boundaries reach 84.8% and 86.6% DRAM utilization. The trailing reductions total only 0.13 ms. Inspect duplicate reads of the bypass gradient and the FP32 expert branch at the consumer boundary while preserving the BF16 residual and FP32 route gradient.
4. **Routing.** Column quantiles, quota and repair top-k take 0.79, 0.76 and 0.61 ms respectively. Quota alone averages 292 launches with 3% issue activity. Prioritize reducing repair stages or combining small launches while maintaining exact assignments. Even eliminating quota would save only 1.4% of the 4× trace.

Muon remains the largest component at 2× (29.2% versus 17.2% at 4×). Its optimizer schedule was unchanged. At 4×, the inverse pack already reaches 97% occupancy, and the two output projection backward operations exceed 90% tensor pipe activity. The next inverse-pack experiment should target a removable read or write.

## Reproduction and limits

Commit `ecdd05b` contains the [backward schedule changes](sparse_sequence_backward.md) measured here. The 303M encoder uses 60 experts, top 4, no shared expert, hybrid NVFP4 forward and MXFP8 backward, MXFP8 attention, vector QKV, per-sequence Sinkhorn and 15-sequence balancing groups. Both profiles use the original full five-step Muon schedules and AdamW on the remaining parameters.

The checkpoint inputs were `default2-841` on GPU 0 and `default4-842` on GPU 1. Both are RTX 5090s. The clean runs ended at 2,655 MHz and 2,782 MHz respectively. The profiler reset optimizer state and set the learning rate to zero. The first replay matched the earlier assignment hash, repair rounds, loss and hits. Both traces show the eight-warp attention kernel with the shared statistics buffer and 16-group inverse packing. The expert grid was 64 × 60 × 6 at 2× and 192 × 60 × 8 at 4×.

Use Torch 2.15.0+cu132, Nsight Systems 2025.6.3 and Nsight Compute 2026.2.1 with the original tuning cache. For each arm use the [profile driver](../benchmarks/profile_sparse_sequence.py) in clean, trace and counter modes with `--ordered-combine-norm --inverse-pack --swiglu-pack recompute`. The three counter passes measure DRAM and L2 bytes, active warps and pipe activity, then local-memory sectors and DRAM throughput. Each used kernel replay with clock and cache control disabled. Local commands, raw reports and scripts live under `autotune_logs/seq-next-1221/three/reprofile/`.
