# 303M Sequence profile after the checkpoint fix

[Interactive breakdown](sparse_sequence_postsave/index.html) · [Operation CSV](sparse_sequence_postsave/operations.csv) · [Timings, counters and launch shapes](sparse_sequence_postsave/summary.json) · [Matched samples](sparse_sequence_postsave/paired.json)

The [P0–P2 default](sparse_sequence_optimizations.md) runs eight 768-wide blocks, bidirectional MXFP8 MHA64, 60 H256 SwiGLU experts, top 4 and no shared expert. The experts use hybrid NVFP4 forward and MXFP8 backward. Each 512-token sequence gets its own Sinkhorn normalization. QB and quota repair balance groups of 15 sequences. Five-step full Muon with Nesterov updates the experts. The other weights use AdamW. Experimental P3 combine and norm fusion is off.

## Same GPU, same weights, same tokens

**4× sustained 18.5–19.5% higher GPU throughput on each 5090.** All eight timing blocks favored 4×. Almost the entire gain came from running the optimizer half as often. Before the first update, both batch sizes scored 16,534 correct out of 18,374 masked targets on each card. Mean losses agreed within 2e-9. Live GPU allocation was unchanged across the paired measurements.

| RTX 5090 | Two 2× steps, ms | One 4× step, ms | Model time, ms | Optimizer time, ms | 4× throughput gain |
|---|---:|---:|---:|---:|---:|
| GPU 0 | 70.72 | 59.16 | 49.02 → 48.44 | 21.70 → 10.70 | +19.5% |
| GPU 1 | 68.34 | 57.69 | 47.63 → 47.51 | 20.71 → 10.17 | +18.5% |

Each sample starts from the same 4× seed 842 weights, resets the optimizer and scale state, and processes 122,880 identical tokens and masks. A runs eight 2× updates. B runs four 4× updates. Both use LR 0.000035, the final scheduled rate for a 0.00035 peak. Times are pooled medians per 30,720 tokens. Medians of individual phases need not add exactly. Throughput gains use the reciprocal of the median within-block time ratio. Each card ran ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between blocks. GPU 0 captured 2× first and GPU 1 captured 4× first. This measures GPU throughput with different numbers of updates. See the [three-seed study](sparse_sequence_seeds.md) for learning results.

## Where each update goes

The two detailed profiles use the final checkpoints from the [checkpoint follow-up](sparse_sequence_seeds.md#checkpoint-follow-up). The 2× job ran on GPU 0 with seed 841 and the 4× job on GPU 1 with seed 842. The end clocks in clean replay were 2,677 and 2,835 MHz. Use the same-device comparisons above when attributing a difference to batch size.

| Measurement | 2× Sequence | 4× Sequence |
|---|---:|---:|
| Sequences / tokens per update | 30 / 15,360 | 60 / 30,720 |
| Updates over 92.16M tokens | 6,000 | 3,000 |
| Steady training, kTok/s | 424.9 | 524.0 |
| Training with validation and saves, kTok/s | 403.5 | 503.8 |
| Peak allocated / reserved during training, GiB | 5.31 / 11.24 | 5.62 / 14.62 |
| GPU model mean, ms | 24.24 | 47.41 |
| GPU optimizer mean, ms | 10.79 | 10.16 |
| GPU update mean ± sample SD, ms | 35.04 ± 0.16 | 57.57 ± 0.09 |
| GPU update minimum / median / p95, ms | 34.54 / 35.05 / 35.27 | 57.37 / 57.59 / 57.68 |

The GPU rows use 50 CUDA event samples after warmup with GPU-resident inputs. The next table uses ten consecutive Nsight Systems steps in ms per update. Overlapping kernels and copies share elapsed time equally. Summing raw Muon durations would count an extra 5.23 and 4.91 ms.

| Component | 2× forward | 2× backward | 4× forward | 4× backward |
|---|---:|---:|---:|---:|
| Attention, projections and RoPE | 2.237 | 6.535 | 4.485 | 12.983 |
| Routed experts and combine | 2.478 | 6.286 | 5.638 | 12.301 |
| Affinities and metadata | 0.408 | 0.718 | 0.684 | 1.155 |
| Sinkhorn | 0.378 | 0.584 | 0.637 | 0.882 |
| QB and initial top-k | 0.828 | — | 1.353 | — |
| Quota repair | 1.206 | — | 1.926 | — |
| RMSNorm and residual | 0.493 | 1.179 | 1.484 | 2.589 |
| LM head, metrics and gradient publication | 0.106 | 0.319 | 0.223 | 0.699 |
| **Total kernel time** | **8.134** | **15.621** | **16.430** | **30.610** |

| Remaining work | 2× ms | 4× ms |
|---|---:|---:|
| Model copies, clears and gaps | 0.689 | 0.752 |
| Muon | 9.973 | 9.431 |
| AdamW, global norm, clip, scale refresh and other update work | 0.997 | 0.989 |
| **Full trace including model** | **35.413** | **58.212** |

The router took 4.12 / 6.64 ms including both passes. Repair averaged 5.23 / 6.09 rounds per layer. At 4×, the quota kernels account for 487 launches but only 1.08 ms. Gaps across the entire GPU trace total 0.60 / 0.62 ms. Most of each step is spent executing kernels.

RTX CuTe kernels cover 29.09 / 47.22 ms including Muon. Inductor Triton accounts for 1.52 / 3.61 ms, RTX Triton 1.21 / 2.25 ms, vendor GEMMs 1.72 / 3.13 ms and ATen CUDA 1.13 / 1.19 ms.

## What the hardware counters show

| Per update | 2× DRAM read + write, GB | 4× DRAM read + write, GB | 2× / 4× L2, GB |
|---|---:|---:|---:|
| Forward | 2.37 + 4.37 | 7.69 + 9.12 | 24.18 / 47.40 |
| Backward | 10.35 + 7.75 | 22.76 + 14.97 | 50.62 / 98.67 |
| Update | 4.44 + 6.96 | 4.43 + 6.97 | 50.48 / 50.50 |
| **Total** | **36.24** | **65.93** | **125.28 / 196.57** |

At equal tokens, 4× cuts optimizer traffic by about 11.4 GB but adds 4.9 GB to the model. The biggest increase comes in forward, where more data reaches DRAM even though L2 bytes per token stay close. At 4× the combine and following residual/norm together move 3.88 GB, versus 2.62 GB across two 2× updates. This pattern is consistent with less cache reuse at the larger working set.

| 4× operation | ms | DRAM GB | DRAM % | L2 % | Tensor % | Occupancy % |
|---|---:|---:|---:|---:|---:|---:|
| Route weight gradient | 1.42 | 2.37 | 94.8 | 44.3 | 0.0 | 91.8 |
| Gather and pack dY and X | 2.74 | 3.45 | 72.1 | 55.6 | 0.0 | 80.8 |
| GLU gradient and pack | 2.11 | 3.28 | 88.4 | 38.0 | 0.0 | 65.0 |
| Reduce dX | 1.01 | 1.67 | 93.3 | 37.9 | 0.0 | 88.1 |
| Inverse RoPE and QK norm | 1.67 | 2.37 | 81.1 | 32.9 | 0.0 | 90.4 |
| QKV pack | 1.90 | 2.81 | 85.4 | 35.7 | 0.0 | 81.4 |
| Attention core forward | 1.16 | 0.68 | 32.2 | 42.7 | 37.5 | 16.1 |
| Attention core backward | 3.47 | 3.09 | 51.2 | 70.9 | 29.5 | 16.4 |
| Output dX and pack | 1.35 | 1.66 | 71.3 | 86.9 | 91.2 | 23.8 |
| Output dW | 1.31 | 0.73 | 38.0 | 71.6 | 90.2 | 10.1 |
| Repair quotas | 1.08 | 0.01 | 13.5 | 6.6 | 0.0 | 29.3 |
| Muon gram | 1.96 | 1.40 | 54.5 | 64.2 | 66.2 | 21.3 |
| Muon apply | 2.53 | 2.25 | 50.5 | 78.2 | 73.5 | 28.1 |
| Muon apply and publish | 1.52 | 2.25 | 87.3 | 57.5 | 41.3 | 31.6 |

DRAM and tensor columns show percentages of sustained peak in individual kernel replays, weighted by their trace time. Tensor activity measures cycles with active tensor pipes. Occupancy measures active warps relative to the hardware limit. DRAM bytes and occupancy each use a dedicated pass. The replay serializes concurrent Muon work. Copy engines, graph conditions and host transfers are outside the byte counts, and writebacks can land on a later kernel.

## Next experiments

1. **Reduce expert backward traffic.** At 4×, gather and pack, the route gradient and the SwiGLU derivative take 6.27 ms and move 9.09 GB. The four expert backward GEMMs take 4.49 ms. Test sharing the dY read between the route dot product and MXFP8 packing, preserving the saved forward output and FP32 reduction order. Check the complete backward path for occupancy loss. An earlier [dual-pack study](sparse_dual_pack.md) showed how local wins can disappear across the full step.
2. **Join inverse RoPE and QK norm backward with QKV gradient packing.** Together they take 3.57 ms and move 5.17 GB at 4×. Have the producer emit packed gradient tiles for both orientations from the same rounded values. Keep the independent weight and X transpose work in the cost model. The two projection backward operations already exceed 90% tensor activity at 4×.
3. **Reduce pressure in attention backward.** The MXFP8 core takes 3.47 ms at 4×. It uses 244 registers per thread, 256 threads per block and 20,528 bytes of dynamic shared memory. Test a smaller live tile or shorter operand lifetimes against the current head-first schedule. Watch for spills and extra dQ reductions. The present core has zero measured local load/store sectors. The counters do not isolate the cost of dQ atomics.
4. **Keep the residual boundary under review.** Combine and the next residual/norm take 2.51 ms at 4×, both near 89% DRAM throughput. [P3](sparse_sequence_seeds.md) already saves time here with a small accuracy trade-off. A follow-up should preserve the original rounding before adopting a new default.

For 2× alone, full Muon is the largest component at 28.2% of the trace. Its Gram and intermediate apply kernels reach 67% and 75% tensor activity. Momentum runs concurrently with the solver, so benchmark any change against the complete two-stream update. AdamW on the other weights takes just 0.37 ms at 4×.

## What remains outside the GPU graph

The training loop took 217.11 / 175.96 seconds. Validation, matrix diagnostics, logging, staging and final publication added 11.30 / 6.98 seconds. Those measurements exclude startup and independent archival to HDD. Snapshot staging accounts for 1.85 / 1.14 seconds. The final background write took 3.78 / 3.09 seconds. Earlier writes overlap training. The combined excess time in the first 50 updates after each intermediate save was just 80 / 41 ms.

A separate CPU replay regenerated all 12,000 windows per job with their original masks and verified both final stream hashes. Preparing examples, hashing the tensors and assembling batches took 0.41 / 0.81 ms per update on average, or 2.47 / 2.44 seconds per run. This estimates the cost of preparing a batch with cached data. It excludes host-to-device transfer and synchronization and is already represented in the training loop.

## Reproduction

Run [the capture driver](../benchmarks/profile_sparse_sequence.sh) with the original tuning cache, the corpus and both final swiglu directories. For this study each GPU ran its own batch size, with a separate clean process before the trace. Torch 2.15.0+cu132, driver 595.112.07, Nsight Systems 2025.6.3 and Nsight Compute 2026.2.1 ran on two local RTX 5090s. The profiles reset the optimizer, set LR to zero and check expert balance, scale bounds and the original Muon schedules. Hardware counter replays unroll the recorded repair loops and must match the assignments, loss and hits.

Local captures and reproduction scripts are under `autotune_logs/postsave-1221/`. The compact report retains timings and hardware counters. The raw Nsight reports remain local.
