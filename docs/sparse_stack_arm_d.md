# Where the 303M sparse encoder spends a step with MXFP8 QKV

[Interactive breakdown](sparse_stack_arm_d.html) · [Operation table](sparse_stack_arm_d.csv) · [Launch records and samples](sparse_stack_arm_d.json.gz) · [Recipe](sparse_recipe.md)

**The optimizer and all routed expert work now take about the same time.**
A full optimizer graph takes 4.71–4.73 ms, about a quarter of a step.
Expert AdamW alone takes 3.73 ms. The next optimizer experiment should
target memory traffic. Routing is the other strong candidate for a
precision-preserving improvement.

The run used [arm D](sparse_qkv_long.md), seed 841 at update 12,000.
Each of eight D768 blocks uses bidirectional MXFP8 attention with 12 heads
of width 64, vector MXFP8 QKV gradient packing, warp RMSNorm backward and
balanced top-4 routing among 60 H256 experts. Each expert receives 512
assignments. The recipe uses hybrid NVFP4 forward, MXFP8 backward, the
default tensor-scaled SwiGLU with BF16 saved product, forward weight
packing, compact AdamW and no shared expert. The [row-scaled SwiGLU
experiment](sparse_dual_pack.md) remains opt-in.

## Ordinary timings

Each row covers 100 samples. CUDA events timed the two training graphs
at zero learning rate, including gradient publication, clipping, AdamW,
model writeback and scale refresh. The changing-window measurements use
the last 100 FineWeb byte windows and include CPU batch construction,
masking, input staging and a synchronized result readback. Neither set
includes compilation, graph capture, validation or checkpoint I/O.

| Work per step | GPU | p50 ms | p95 ms | p99 ms | Median input tokens/s |
|---|---:|---:|---:|---:|---:|
| Frozen graphs | 0 | 19.161 | 19.674 | 19.688 | 400,820 |
| Frozen graphs | 1 | 19.348 | 19.371 | 19.379 | 396,938 |
| Changing windows | 0 | 19.552 | 19.725 | 19.816 | 392,806 |
| Changing windows | 1 | 19.069 | 19.272 | 19.329 | 402,754 |

The denominator is 7,680 input bytes per step, including unmasked
positions. GPU 0 used 12 warmups and GPU 1 used 80. Frozen model and
optimizer medians were 14.451 and 4.711 ms on GPU 0, and 14.617 and
4.729 ms on GPU 1. Both runs held 3,829.8 MiB allocated before and after
the sample sets. Replay peak was the same and reserved memory was 5,886 MiB.
These are warmed graph allocations.

Both frozen series shifted by about 0.5 ms partway through. The final
40 samples had medians of 19.153 and 18.842 ms. A separate 160-step
Systems capture on GPU 1 with the same event placement stayed between
18.886 and 18.959 ms. It did not reproduce that shift. The cause is
unresolved. Use interleaved comparisons for sub-millisecond changes.
Changing windows matched across GPUs on losses and repair counts.
The summed number of repair rounds ranged from 38 to 52, with median 44.

## Step breakdown

The current column uses five ordinary Nsight Systems step replays on
GPU 1, averaging 18.879 ms. The [earlier trace](sparse_stack.md) used
GPU 0, an earlier checkpoint, BF16 QKV and the earlier routing, output
projection and norm schedules. The columns show where time moved across
snapshots. For controlled comparisons see the [routing and backward
study](sparse_stack_optimizations.md) and [QKV and norm pairs](sparse_qkv_norm.md).

| Component | Previous ms | Forward ms | Backward ms | Current total ms | Step share |
|---|---:|---:|---:|---:|---:|
| Routed experts | 4.813 | 1.128 | 3.545 | 4.674 | 24.8% |
| Optimizer kernels | 4.662 | | | 4.656 | 24.7% |
| Attention and projections | 6.922 | 1.150 | 3.314 | 4.464 | 23.6% |
| Router | 3.522 | 2.549 | 0.795 | 3.344 | 17.7% |
| RMSNorm and residuals | 1.348 | 0.229 | 0.503 | 0.732 | 3.9% |
| LM head and loss | 0.172 | 0.078 | 0.106 | 0.184 | 1.0% |
| Publication and metrics | 0.082 | | | 0.081 | 0.4% |
| Copies, fills and gaps | 0.786 | | | 0.745 | 3.9% |
| Total | 22.306 | 5.134 | 8.263 | 18.879 | 100% |

The 1,990 kernels occupied 18.134 ms. QKV dX and dW ran concurrently
for 0.139 ms in total. Each kernel gets half of its overlap in the
table. Raw durations remain in the archive. Copies and fills used
0.133 ms and gaps between activities used 0.612 ms. Gaps alone do not
establish host launch overhead.

CuTe kernels occupied 14.161 ms, RTX Triton 1.296 ms, Inductor Triton
1.035 ms, ATen CUDA 1.121 ms and vendor GEMMs 0.521 ms. QKV packing
plus GEMMs took 1.405 ms compared with 3.435 ms previously. The
attention core itself took 0.322 ms forward and 0.966 ms backward.

## What to try next

1. **Eliminate the expert gradient reread for clipping.** Two BF16 norm
   kernels took 0.361 ms out of a 0.390 ms global norm. Accumulate
   partial sums of squares from the final rounded gradients in gate/up
   and down dW. Keep the final global reduction before updates. At most
   1.9% of a step is available before epilogue overhead. Check clipping
   on both sides of the threshold and measure any dW slowdown.
2. **Reduce repeated router work.** Routing launched 1,517 kernels. Repair
   consumed 1.296 ms across 46 rounds, including 0.860 ms in 460 quota
   launches. Column quantiles took 0.386 ms. Profile the quota passes
   together and test fewer dependent launches while preserving assignments
   and tie breaks on changing inputs.
3. **Evaluate smaller expert moments as a separate numerical experiment.**
   The compact update moves about 20 logical bytes per expert parameter
   across FP32 masters, BF16 gradients, both BF16 moments and model
   writeback. Halving moment payloads saves four bytes per parameter,
   or 1.13 GB across 283,115,520 weights. At the existing update rate
   that corresponds to roughly 0.75 ms before scale traffic, quantization
   and occupancy costs. This estimate assumes unchanged effective bandwidth.
   It requires training validation.

## Hardware counters

The model graph moved 12.04 GB through DRAM and 39.83 GB through L2.
The optimizer graph moved 7.11 GB through DRAM and 7.20 GB through L2.
Whole-graph DRAM utilization was 48.2% for the model and 83.2% for the
optimizer. Tensor pipe activity was 17.7% for the model. It includes
many non-GEMM kernels. The model and optimizer graphs execute sequentially.

| All eight blocks | ms | DRAM % | L2 % | Tensor pipe % | Issue % |
|---|---:|---:|---:|---:|---:|
| Expert gate/up AdamW | 2.481 | 86.2 | 25.3 | 0 | 12.1 |
| Expert down AdamW | 1.244 | 86.6 | 30.5 | 0 | 14.6 |
| Global gradient norm | 0.390 | 91.5 | 41.3 | 0 | 6.8 |
| Small parameter AdamW | 0.371 | 83.7 | 22.6 | 0 | 7.7 |
| Capacity repair quota | 0.860 | 2.1 | 2.6 | 0 | 0.5 |
| Column quantiles | 0.386 | 9.0 | 35.2 | 0 | 7.4 |
| Gather and pack dY and X | 0.701 | 79.3 | 65.2 | 0 | 36.6 |
| Transpose and pack expert weights | 0.559 | 86.3 | 37.3 | 0 | 34.1 |
| Gate/up dW | 0.453 | 83.2 | 72.4 | 56.5 | 12.0 |
| SwiGLU derivative and packing | 0.357 | 89.7 | 40.0 | 0 | 25.1 |
| Attention backward core | 0.966 | 38.3 | 54.8 | 23.5 | 21.6 |
| Output projection dW | 0.685 | 10.7 | 48.8 | 42.4 | 24.9 |
| QKV forward GEMM | 0.338 | 14.2 | 82.0 | 69.2 | 12.9 |
| QKV vector packing | 0.317 | 89.3 | 52.6 | 0 | 28.5 |

Kernels reaching at least 70% DRAM throughput accounted for 9.62 ms
(51% of the trace). This includes 1.21 ms also above 70% L2 throughput.
The expert updates alone moved 5.61 GB. Their single-pass byte count
and ordinary duration imply about 1.51 TB/s. Quota work averaged only
1.87 µs per launch. Of its 460 launches, 138 used one CTA and 92 used
60 CTAs on 170 SMs. The low issue rate and small grids make combining
passes a better experiment than changing arithmetic precision.

Attention backward used 244 registers per thread, 20,528 bytes of
dynamic shared memory and no measured local-memory load or store sectors.
It is the largest individual model operation by cumulative time. Check
whether a smaller tile improves issue rate before changing precision.
Gate/up dW used 168 registers per thread, 85,024 bytes of dynamic shared
memory and 184,320 local load and store sectors each across eight launches.
That is a reason to check register pressure when adding norm partials.
Local-memory traffic alone does not prove spilling.

The timeline came from Nsight Systems 2025.6.3. Nsight Compute 2026.1.1
used separate processes, with clock control and cache flushing disabled.
GPU 0 supplied the primary ordinary samples and detailed kernel counters.
GPU 1 supplied the second timing run, both Systems traces, single-pass
DRAM byte counts and whole-graph counters. Both cards ran driver 595.112.07,
Torch 2.15.0+cu132 and CuTe DSL 4.9. The base revision was `b1c7149` with
local shared-expert and experimental SwiGLU changes. Both options were
off for the measured model.

Counter collection replayed the same compiled capacity repair body for
9, 9, 6, 4, 5, 4, 5 and 4 rounds to avoid profiling conditional CUDA
graphs. Ordinary timings used the actual conditional graph. All eight
assignment tensors matched by digest across captures. Loads were 512 and
the loss on 1,190 masked targets was 0.47990754. These checks establish
the workload for profiling. No training or convergence test was run here.

The counter join matched kernel identity, grid, block and order for
1,928 launches. It excludes 62 repair conditions (0.051 ms). Individual
node traffic can differ from graph traffic because replay changes cache
reuse and writeback attribution. Percentages are weighted by matching
Systems durations. Units for traffic are decimal. The archive preserves
raw values including invalid ratios.
Occupancy exceeded 100% for 223 kernel measurements and short-scoreboard
stalls exceeded 100% for six. Both metrics are excluded from grouped
results.

## Reproduction

Use Torch 2.15.0+cu132, CuTe DSL 4.9, the study corpus, a new directory
and the arm D checkpoint. The driver below runs the core captures on
one idle RTX 5090. The two additional commands reproduce the warmup
and event-placement checks. Rebuild the archive after adding them.

```bash
export CUDA_VISIBLE_DEVICES=0 CHECKPOINT=/path/to/step-12000.pt OUT=/path/to/new-study
ARM_D=1 bash benchmarks/profile_sparse_stack.sh
python -m benchmarks.profile_sparse_stack --arm-d --warmup 80 \
  --checkpoint "$CHECKPOINT" --output "$OUT/stable.json"
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$OUT/series" \
  python -m benchmarks.profile_sparse_stack --arm-d --warmup 80 --timeline \
  --timeline-series 160 --checkpoint "$CHECKPOINT" --output "$OUT/series.json"
python -m benchmarks.sparse_stack_report "$OUT" "$OUT/sparse_stack_arm_d.json.gz"
python -m benchmarks.sparse_stack_view "$OUT/sparse_stack_arm_d.json.gz"
```
