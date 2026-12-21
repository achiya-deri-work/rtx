# Three optimization passes on the 303M sparse encoder

The model and optimizer together took **3.02% less GPU time** with exact
expert Muon plus AdamW. AdamW alone improved by **1.18%**, below the
2% threshold used here. The model portion saved about 0.22 ms in both
recipes. Most of the additional Muon gain came from loading FP32 state
while the last matrix product was in flight.

[Measurements, schedules and gradient checks](sparse_encoder_cycles.json)

## Before and after on the same GPU

| Recipe and device | Forward + backward, ms | Optimizer, ms | GPU step, ms | Paired latency change |
|---|---:|---:|---:|---:|
| Compact AdamW, 5090 #0 | 13.962 → 13.743 | 4.709 → 4.703 | 18.672 → 18.447 | −1.18% |
| Exact expert Muon + AdamW, 5090 #1 | 13.741 → 13.517 | 10.736 → 10.222 | 24.475 → 23.736 | −3.02% |

Each row compares the starting working tree with the optimized tree in
separate processes on one card. Compare within a row. Both cards ran
the same 12,000-step seed 841 checkpoint with fresh optimizer state,
peak LR 0.00035 and identical input windows. Each CUDA event sample
averages eight successive updates, excluding input copies and resets.
Four groups ran ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four
seconds between groups, giving 128 timed steps per arm. A is the
starting tree. Times are medians, and changes use paired group ratios.
Both recipes improved in every group. Allocator measurements stayed
flat in each worker.

## Final recipes on one 5090

GPU 1 ran both optimized recipes with CPU example generation, hashing,
mask counts, host-to-device copies and synchronous metric reads. Each
mask rate used 256 timed steps per recipe in 16-step samples, repeating
the same windows. The two arms received identical data. Throughput uses
the total duration. Exact Muon cost 30.4–30.6% more time per step.

| Targets | Recipe | Median ms | p95 ms | Tokens/s |
|---:|---|---:|---:|---:|
| 15% | Compact AdamW | 18.43 | 18.72 | 416,278 |
| 15% | Muon + AdamW | 24.07 | 24.37 | 318,814 |
| 30% | Compact AdamW | 18.38 | 18.54 | 417,643 |
| 30% | Muon + AdamW | 23.97 | 24.15 | 320,326 |

In the JSON, GPU pairs use A for baseline and B for optimized.
The final same-card comparison uses A for AdamW and B for Muon plus
AdamW. Its CUDA event times cover eight updates per sample. The host
arrays contain individual step times in milliseconds.

## What changed

1. **Routing.** Four byte passes select the exact FP32 column rank on
   the wide path. Forty calls for 7,680 tokens and 60 experts took 21.5%
   less time on random scores, 23.8% less on ties and 22.5% less on
   margins. A separate quota barrier change saved only 1.3% and was
   dropped.
2. **Expert backward.** Reduce the input gradient immediately after its
   GEMM on the local NVFP4 D768 H256 top-4 capacity-512 path. A layer
   replay with captured inputs and synthetic saved activations fell from
   423 to 396 µs. In the second and third traces on GPU 0 the reduction
   fell from 0.279 to 0.084 ms and routed backward from 3.468 to 3.235 ms.
   Sharing one token gradient across four experts slowed packing.
3. **Exact Muon.** Give single-use FP32 momentum and master weights a
   streaming cache hint. The fully unrolled publisher reads master weights
   after starting the first panel copy. Both banks picked this option on
   GPU 1. The tuner still offers shorter schedules. Prefetch alone varied
   in direction. Streaming alone saved 2.8% and the combination saved 4.3%
   on repeated layer inputs. Those isolated trials showed timing variation.
   The full-step comparison above is the decision metric.

Attention backward remained at 3.39–3.40 ms in the last two traces.
Lane shuffles, traversal, unrolling and staging saved at most 1.51% in
paired core tests. Decoding the attention output through a dense temporary
changed 221 weight-gradient entries. Neither change shipped.

The first trace profiled both recipes on GPU 1. The next two profiled
AdamW after routing and Muon after expert reordering on GPU 0, before the
Muon state change. Trace times divide overlapping intervals among active
kernels across four steps. Cross-card traces help locate costs. The
within-card comparisons above establish the speedups.

## Numerical scope

The bidirectional model uses 15 × 512 tokens, 60 routed experts per
layer, SwiGLU, MXFP8 attention and QKV, warp RMSNorm and hybrid NVFP4
expert forward with MXFP8 backward. Muon runs all five Newton–Schulz
iterations and uses AdamW elsewhere. The tests exercised both SwiGLU
and SiTU gradients, changed graph inputs, ties and extreme magnitudes.

- Loss, route hashes and repair rounds matched on 16 reset windows per
  recipe. Master weights, gradients, optimizer states and scales passed
  finite or range checks.
- Three consecutive split updates on eight copies of a captured layer
  matched all 64 tensors exactly, including the master weights, BF16
  copies, momentum and peaks.
- Full-model gradients vary across replays. On one fixed window the
  median relative L2 difference from the first baseline replay was
  0.929% for seven further baseline replays and 0.943% for eight
  optimized replays. The optimized range was 0.899–1.005%. This check
  measures short replay stability. Long-run convergence remains untested.

The measurements used Torch 2.15.0+cu132 on HOME. They include local
training and profiling code present before the three passes. The private
solver baseline is recorded in 6ef6218. The optimization commits are
7e5147f, ae588e8 and 4b24afd.
