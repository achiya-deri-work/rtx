# Where the 303M sparse encoder spends a training step

For the current vector QKV recipe, see the [arm D reprofile](sparse_stack_arm_d.md).

20 December 2026 · [Interactive operation explorer](sparse_stack.html) · [Operations and counters](sparse_stack.csv) · [Launch records and samples](sparse_stack.json.gz)

Follow-up measurements cover [routing and backward](sparse_stack_optimizations.md)
and [QKV, RMSNorm and the shared expert](sparse_qkv_norm.md).
The measurements below describe the original implementation.

**Start with output-projection dW and routing repair.** Output dW alone
takes 1.066 ms at 29% tensor activity. Capacity repair takes 1.367 ms
across many small dependent launches. In contrast, the 3.728 ms expert
optimizer already reaches 86–87% of sustained DRAM throughput. The
measured model has no shared branch. Its separate H256 test is below.

## Scope

This is the [303M byte encoder](sparse_mlm.md), loaded from the seed 841
SwiGLU checkpoint at update 12,000. The measured recipe uses eight D768
blocks, 12 heads of width 64, 15 bidirectional 512-token sequences and one
balanced pool of 7,680 tokens per layer. Each token visits four of 60 H256
experts. Each expert processes 512 slots, or 30,720 assignments per layer.
The training windows have no internal document separators. Attention uses
the variable-length API with uniform lengths here.

The [hybrid](sparse_outer_training.md) run uses MXFP8 attention with a
combined BF16 QKV projection and MXFP8 output storage, NVFP4 routed
forward, BF16 saved expert state and MXFP8 routed backward. It packs
weights on each forward, uses the compiled SwiGLU, and leaves the
experimental RMS packing, gate epilogue and fast backward disabled.
The compact optimizer keeps FP32 masters and BF16 expert moments.
The model has **302,625,040 parameters**, of which 283,115,520 are
in routed matrices. It has **no shared expert**. A separate experiment
below measures one.

## Ordinary timing

Local RTX 5090 GPU 0, Torch 2.15.0+cu132, CuTe DSL 4.9. CUDA events
measured the captured graphs after warmup. Both graphs ran on each of
100 frozen replays. A second set used 100 distinct final training windows
and the ordinary input and result path. The weights were held fixed at
zero learning rate with freshly initialized optimizer state. AdamW,
clipping and scale refresh still ran. Compilation, evaluation, checkpoint
I/O, telemetry and data download are outside both measurements.

| Measurement | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| Model, loss, backward, gradient publication, accuracy | 18.073 | 18.089 | 18.094 |
| Optimizer and scale refresh | 4.738 | 4.743 | 4.746 |
| Both CUDA graphs | 22.812 | 22.827 | 22.834 |
| CPU preparation and digest on changing windows | 0.219 | 0.289 | 0.483 |
| Changing windows through synchronized result readback | 23.133 | 23.346 | 23.418 |

The graph and changing-window medians correspond to 336.7k and 332.0k tokens/s. The changing
window timing includes input copies and the loss, norm and hit-count
readback. Reading extra profiling fields such as repair counts is outside
that timer. The steady-state allocated memory was 3,871,375,872 bytes
(3.61 GiB) before and after both sets. Peak reserved was 5.70 GiB. These
figures exclude cold compilation and capture peaks.

## Complete trace

Five ordinary Nsight Systems replays averaged **22.306 ms** from first to
last GPU activity. All percentages below use that time. Summed kernel
durations for forward including loss were 6.177 ms and backward 10.599 ms.
The additional tasks below reconcile the trace. The uninstrumented CUDA
event median is the reference for throughput.

| Component | Forward ms | Backward ms | Other ms | Step | Kernel launches | DRAM read + write MB |
|---|---:|---:|---:|---:|---:|---:|
| Attention including projections and QK prologue | 2.004 | 4.918 | | 31.03% | 121 | 2,030 |
| Routed experts including dispatch and combine | 1.153 | 3.660 | | 21.58% | 153 | 6,993 |
| Optimizer, clipping, writeback, scales | | | 4.662 | 20.90% | 81 | 7,017 |
| Router and assignment | 2.705 | 0.817 | | 15.79% | 1,549 | 855 |
| RMSNorm and residual fusions | 0.235 | 1.112 | | 6.04% | 52 | 1,036 |
| Tied LM head and loss | 0.081 | 0.091 | | 0.77% | 13 | 65 |
| Gradient publication and accuracy | | | 0.082 | 0.37% | 36 | 93 |
| Copies and fills | | | 0.135 | 0.61% | | |
| Inter-activity gaps | | | 0.651 | 2.92% | | |

The 2,005 kernels took 21.520 ms. Each replay also contained 229
device copies (30.96 MB), 17 memsets (7.90 MB) and two small host copies
(672 bytes). GPU intervals were serialized. Gaps include scheduling and
conditional dependencies. Treating the entire gap as CPU launch overhead
would overstate the case for more CUDA graphs.

A fused operation is counted once. The first embedding lookup is included
with pre-attention norm. The attention residual runs inside output
projection. The MoE residual runs with the next norm. Norm gradients
include adds, casts, reductions and some boundary work. Q/K normalization
and RoPE belong to attention. Computing the derivative of selected route
weights from expert outputs belongs to the experts. Propagating through
metadata and Sinkhorn belongs to the router.

## Implementation coverage

| Implementation | Forward ms | Backward ms | Update and other ms | Calls | Step |
|---|---:|---:|---:|---:|---:|
| RTX CuTe DSL | 3.618 | 5.369 | 3.728 | 1,186 | 57.0% |
| PyTorch-dispatched vendor GEMMs and split-K reductions | 1.422 | 2.499 | | 92 | 17.6% |
| Inductor-generated Triton | 0.820 | 1.122 | 0.009 | 562 | 8.7% |
| RTX handwritten Triton | 0.216 | 1.467 | | 32 | 7.5% |
| Native ATen CUDA | 0.101 | 0.142 | 1.008 | 133 | 5.6% |

These are the actual implementations in one execution. The vendor
CUTLASS symbols are separate from the CuTe DSL kernels maintained in
RTX. The attention core and Q/K/V preparation use CuTe. The output
weight pack, projection, dW and dX are still handwritten Triton.


## Arithmetic and memory pressure

The two graphs have different limiting factors. Whole-graph counters
showed **39.1% DRAM throughput and 26.0% tensor activity** during the
model graph, versus **83.6% DRAM and zero tensor activity** during the
update. Graph-level long-scoreboard stalls were 51.6% and 55.6%.
These dependency stalls can include cache hits, memory operations and
other waiting. They do not imply DRAM saturation by themselves.

For a reproducible screen, assign each kernel to the resources where
its measured throughput or tensor-pipe activity reached 70% of sustained
peak. This threshold flags resource pressure. It cannot prove the limiting resource.
The archive includes results at 60%, 70% and 80%.

| Resource reaching 70% | Kernel time ms | Share of trace |
|---|---:|---:|
| DRAM only | 8.323 | 37.31% |
| DRAM and L2 | 0.724 | 3.25% |
| Tensor pipe only | 3.861 | 17.31% |
| L2 only | 0.227 | 1.02% |
| Below threshold on all three | 8.336 | 37.37% |
| Predicates, copies, fills and gaps outside this screen | 0.836 | 3.75% |

The last large group includes reductions, issue and dependency limits,
and kernels too small for the whole GPU. Many of the grouped GEMMs show
both substantial tensor activity and high memory traffic. The next
tables show the resource mix. TC means tensor pipe active cycles relative
to sustained peak. DRAM and L2 are throughput percentages. All three
use elapsed cycles. They are diagnostic counters from a separate run.

### Attention

| Operation, all eight layers | ms | DRAM % | L2 % | TC % |
|---|---:|---:|---:|---:|
| QKV forward BF16 | 1.251 | 6 | 31 | 71 |
| QKV dX | 1.124 | 15 | 62 | 78 |
| QKV dW | 1.010 | 20 | 47 | 86 |
| MXFP8 attention forward core | 0.311 | 22 | 32 | 28 |
| MXFP8 attention backward core | 1.003 | 38 | 55 | 23 |
| Output projection with residual | 0.203 | 33 | 45 | 34 |
| Output dX and dO preparation | 0.401 | 29 | 66 | 72 |
| Output dW | 1.066 | 7 | 37 | 29 |
| Inverse RoPE and Q/K normalization backward | 0.299 | 66 | 38 | 0 |

QKV alone takes **3.385 ms**. The three BF16 GEMMs sustain approximately
174, 193 and 215 TFLOP/s of useful matrix work on the ordinary trace.
Math-pipe throttle accounts for 45–65% of the warp stall samples in
those GEMMs. A different precision recipe could help, subject to
qualification. Removing a reshape is unlikely to recover much.

The more attractive precision-preserving target is **output dW**.
It sustains about 68 TFLOP/s. The Triton kernel launches 288 CTAs for
a 768 × 768 result on 170 SMs, keeps the full 7,680-token reduction
local and decodes saved MXFP8 output as it goes. Tensor activity and
DRAM are both low. Test more parallel reduction work, alternate tiles
or a tuned GEMM fed by a separate decode. Charge any scratch, decode and
final reduction to the comparison. Partial sums can change rounding.
The score/softmax/value cores together take 1.314 ms, just 5.9% of
the step. Q, K and V packing together take another 0.188 ms.

### Routed experts

| Operation, all eight layers | ms | DRAM % | L2 % | TC % |
|---|---:|---:|---:|---:|
| Gate/up weight packing | 0.276 | 81 | 30 | 0 |
| NVFP4 gate/up GEMM | 0.170 | 67 | 84 | 58 |
| SwiGLU and first AMAX reduction | 0.066 | 85 | 32 | 0 |
| Product and down weight packing | 0.198 | 81 | 30 | 0 |
| NVFP4 down GEMM | 0.163 | 77 | 76 | 32 |
| Combine | 0.110 | 87 | 33 | 0 |
| Transpose and pack backward weights | 0.521 | 85 | 38 | 0 |
| Gather and pack dY and X | 0.668 | 78 | 66 | 0 |
| MXFP8 down dX | 0.202 | 77 | 60 | 49 |
| GLU derivative and packing | 0.379 | 89 | 40 | 0 |
| Route weight gradient | 0.618 | 78 | 39 | 0 |
| MXFP8 down dW | 0.221 | 65 | 62 | 50 |
| MXFP8 gate/up dX | 0.360 | 83 | 70 | 54 |
| MXFP8 gate/up dW | 0.425 | 81 | 71 | 56 |
| Reduce dX | 0.266 | 88 | 27 | 0 |

Six expert GEMMs account for **1.541 ms out of 4.813 ms**. The remaining
3.27 ms include packing, gather, derivatives and reductions. The route
weight gradient takes 0.618 ms for the dot product of routed dY and the
saved expert output. The main opportunity is to avoid reading the same
operands twice. The [prior backward study](sparse_packing.md) found
little whole-step benefit from index reuse alone. A combined preparation
and route dot needs a register and occupancy check. The
[gate epilogue](sparse_gate_epilogue.md) and [optimizer weight
packing](sparse_writeback.md) already have negative full-path evidence.

The trace also contains one late 23 µs SwiGLU materialization from the
first layer’s preactivations for backward. The first reduction and this
materialization use the same source. Its scope is one layer. Local-memory
load and store sectors concentrate in the grouped GEMMs. Graph-level
counts were 645,120 sectors per direction (20.64 MB each). The counters
alone do not identify individual register spills.

### Router

Routing uses 1,325 forward and 224 backward launches. Hard capacity repair
alone costs 1.367 ms, including 0.944 ms of quota work, 0.228 ms building
proposals, 0.146 ms of top-k and 0.050 ms of predicates. The quota group
averages 1.83 µs per launch, 2% DRAM, 2% L2 and 1% issue activity.
The cached quota selectors use 60 CTAs. Other quota stages include
single-CTA launches. Small grids and sequential dependencies matter here.

Column quantiles cost 0.449 ms versus 0.079 ms for row quantiles.
The column kernel uses 60 CTAs and shows 21% barrier stalls. Sinkhorn
rows and columns together cost 0.652 ms across both directions, plus
0.020 ms of setup and finish. Reducing exponent cost addresses only a
fraction of routing. Quota batching and column parallelism deserve the
first experiments, with exact capacity, tie breaking and assignments
checked on changed inputs.

The frozen step used 43 repair rounds across the eight blocks.
On 100 changing windows, the median was 44, range 36–49. The correlation
of total rounds with wall time after CPU input preparation was 0.976.
A linear fit gave 41.9 µs per additional round. This is descriptive
evidence on this checkpoint. Layers one and two took 0.444 and 0.387 ms
of forward routing compared with 0.267 ms in layer seven.

### Norms, residuals, optimizer and smaller work

* RMSNorm and residual backward consumes 1.112 ms. The pre-attention and
  pre-router groups contribute 0.529 and 0.519 ms. Their DRAM rates
  were 26% and 21%, with 15% and 24% barrier stalls. Both generated
  reductions launch 480 CTAs followed by six-CTA reductions. These
  fusions deserve a reduction-layout experiment. The corresponding
  forward MoE residual and norm already reach 84% DRAM.
* Expert AdamW takes 3.728 ms and reaches 86–87% DRAM throughput. It
  moves about 5.63 GB per step in the node capture, consistent with
  FP32 master read/write, BF16 gradient read, two BF16 moment
  read/writes and BF16 parameter output. Clipping and peak collection
  are integrated for the experts. Gradient norm takes 0.392 ms at 91%
  DRAM and PyTorch fused AdamW for smaller parameters takes 0.371 ms
  at 84%. Removing a pass has more potential than tweaking arithmetic.
* The tied projection, embedding gradient and cross entropy together
  account for 0.172 ms. Gradient publication takes 0.069 ms. Accuracy
  costs 0.012 ms. Neither CPU input preparation nor metric work is a
  leading cost at this batch size.

## Next experiments

1. Benchmark alternative BF16 output dW schedules against the existing
   saved MXFP8 output, including conversion, scratch and reduction.
2. Reduce sequential quota work and parallelize column quantiles.
   Use the 100-window distribution to catch long repair tails.
3. Reduce repeated reads in expert backward, especially dY preparation
   and route gradients. Verify both numerical parity and peak memory.
4. Change norm backward reduction geometry while preserving the incoming
   FP32 gradient and BF16 residual boundaries.
5. Evaluate MXFP8 QKV as a separate precision experiment. Its three
   existing BF16 GEMMs are already tensor-heavy.


## Shared expert sensitivity

There is no shared expert in the timed model. To estimate the cost of
adding one, the separate GPU 1 experiment ran `BalancedMoE._with_shared`
on the frozen block-4 inputs. It used the first routed expert’s weights
as a stand-in, 7,680 tokens, D768, H256, a zero FP32 routed contribution,
and the recorded upstream gradient. The NVFP4 MoE shared path uses an
MXFP8 dense MLP. The harness captured forward and backward separately
and checked each against its own uncaptured execution. It does not
estimate training quality or interaction with other layers.

| Isolated schedule | Forward µs | Backward µs | Combined µs |
|---|---:|---:|---:|
| Fixed MXFP8, recompute | 314.7 | 440.3 | 754.3 |
| Prequantized MXFP8, saved MXFP8 product | 79.5 | 200.7 | 282.0 |
| Quick-tuned MXFP8, recompute | 57.0 | 159.7 | 216.7 |
| Compiled BF16 | 69.1 | 118.8 | 188.0 |

Each column is the median of 200 samples measured separately. A second
interleaved test used ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with
four-second gaps and 128 replays per sample. BF16 took 59.25 µs versus
45.19 µs for tuned MXFP8 on forward (1.31×). With backward, BF16 took
188.46 µs versus 217.14 µs (0.868×). At H256, check backward before
choosing shared precision. None of these numbers are included in step
totals.

## Method and limitations

Nsight Systems 2025.6.3 supplied ordinary graph times. Nsight Compute
2026.1.1 on this system failed during warmup with the router's conditional
CUDA graph. Individual-node profiling triggered the capacity assertion
and whole-graph profiling crashed during graph launch. Neither failed
run contributes results.

For counters only, the harness issued the same compiled repair body
exactly 9, 7, 5, 5, 5, 5, 3 and 4 times. The eight assignment tensors
matched by SHA-256, loads were all 512 and the frozen loss matched
exactly (0.4907025993) before and after profiling. The ordinary graph
supplies every reported kernel time. The pre-capture gradient norm was
0.543398 in the timing run and 0.543351–0.543377 in the counter runs.
These replay checks do not establish gradient equivalence or learning quality. The counter join requires matching
names, grids, block dimensions and order. It covers 1,946 of 2,005
kernel launches. The 59 omitted condition checks account for 0.050 ms.

* GPU 0 supplied the Systems trace, event samples and the detailed
  multi-pass node counters. GPU 1 supplied the separate single-pass
  node DRAM bytes, graph-level counters and shared-expert experiment.
  Both are local RTX 5090s. Clock control and cache flushes were disabled.
* Graph-level counters capture reuse across launches. The model and
  optimizer graphs moved 11.70 and 7.11 GB through DRAM respectively.
  Their L2 traffic was 45.70 and 7.20 GB. Single-pass node byte counts
  differ because of profiling overhead, cache state, intervening copies
  and writeback attribution. Avoid interpreting a kernel's DRAM reads
  as its logical operand size. Bytes use decimal units.
* Per-operation percentages weight node measurements by the matching
  ordinary trace durations. Tensor, memory, stall and occupancy percentages
  have different denominators and overlap. They indicate pressure.
  They cannot by themselves establish how much faster a rewrite will run.
* Two multi-pass ratios failed a physical range check. Occupancy exceeded
  100% on 231 launches and short-scoreboard stalls did so on nine.
  Both fields are excluded from every grouped table. The raw archive
  retains them for diagnosis only. Check individual percentages against
  single-pass byte counts, whole-graph counters and ordinary timings.
* The analyzer validates this compiled graph layout. Recheck its labels
  when changing Inductor, the training recipe, shapes or routing code.
  The compressed archive contains per-launch symbols, geometry, registers,
  shared memory, five timings, joined counters and the training samples.

## Reproduction

Use the same seed 841 checkpoint, FineWeb corpus and block-4 fixture as
the [original sparse profile](sparse_moe_profile.md). From the checkout,
choose one idle 5090, a new output directory on a large volume and the
Torch environment. The sequential driver consolidates the individual
captures above onto one GPU. Nsight Compute requires counter access and
the full set of kernel replays can take several minutes.

```bash
CUDA_VISIBLE_DEVICES=0 CHECKPOINT="$CHECKPOINT" FIXTURE="$FIXTURE" OUT="$OUT" \
  bash benchmarks/profile_sparse_stack.sh
```
