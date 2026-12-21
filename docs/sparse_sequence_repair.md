# 303M Sequence residual gradients and routing repair

[Paired samples, traces and numerical checks](sparse_sequence_repair.json) · [P0/P1 baseline](sparse_sequence_panels.md)

Compared with `78cd39d`, the residual and routing changes through `d313b7e`
cut update latency by **0.79% at 2× and 1.16% at 4×**.
All four timing blocks favored B at each size. Both gains fall inside
the benchmark's 2% tolerance for a full update. These are short replays
of trained checkpoints. Sustained training and convergence remain untested
for this revision.

## Direct comparison of the complete series

[All paired samples and numerical checks](sparse_sequence_combined.json)

| Workload | 3ac3756 | d313b7e | Paired speedup | Latency reduction across four blocks |
|---|---:|---:|---:|---:|
| 2×, 15,360 tokens | 32.945 ms | 32.312 ms | 1.0196× | 1.90–1.96% |
| 4×, 30,720 tokens | 56.362 ms | 54.780 ms | 1.0292× | 2.72–2.89% |

The complete series includes the [initial backward schedules](sparse_sequence_backward.md)
at `ecdd05b`, the [expert panels and attention changes](sparse_sequence_panels.md)
at `78cd39d`, the residual changes at `516d90f` and routing at `d313b7e`.
Only the initial backward schedules have a matched 3,000-update training run.

A separate worker for each revision loaded a clean source export. Both
workers stayed warm on the same GPU and took turns replaying the six
updates described under [Controls](#controls). The timer used CUDA events
inside each worker. Each sample included the optimizer. All 12 single-update
checks matched assignment hashes, repair rounds, losses and correct predictions.
The largest relative change in gradient norm was below 0.005%.

The 2× result is just inside the 2% screening tolerance. All four blocks
agreed within 0.07 percentage points, and both timing orders favored the
new code. We kept the smaller improvements because they also reduced the
targeted work in the individual profiles. These four blocks share one
session per GPU and do not provide independent training replicates.

## GPU time per update for P2 and P3

| Measurement in ms | 2× before | 2× after | 4× before | 4× after |
|---|---:|---:|---:|---:|
| Residual gradients and RMSNorm gain reductions | 1.024 | 0.869 | 2.383 | 2.051 |
| Repair top-k | 0.304 | 0.210 | 0.613 | 0.403 |
| Repair quota | 0.548 | 0.518 | 0.759 | 0.724 |
| All repair including proposals and conditions | 1.017 | 0.892 | 1.609 | 1.363 |
| **Full update including optimizers** | **32.599** | **32.325** | **55.490** | **54.841** |

The full update uses median unprofiled GPU time divided by six updates.
Percentages use paired ratios within each block. The residual row comes
from two separate six-update Torch traces per arm in ABBA order. Repair
rows use ten Nsight Systems updates per arm to count every iteration of
the conditional graph. The baseline Systems traces are the saved P0/P1
profiles on the same respective devices. Times from different traces
should not be added to predict the full update.

## P2 · Residual gradients

For D768 at 15,360 or 30,720 rows, each warp accumulates RMSNorm gain
gradients across 16 rows and reads the bypass gradient alongside the
activation and upstream gradient. The intermediate FP32 gain buffer per
boundary shrinks from 11.25 to 2.8125 MiB at 2× and from 22.5 to 5.625 MiB
at 4×. This is temporary storage per call. The graph can reuse that
storage across layers.

The BF16 residual gradient and unrounded FP32 gradient sent to the experts
matched exactly. The FP32 gain reduction uses a different addition order.
Across four isolated calls at each size, the largest relative L2 change
in the gain gradient was 2.11e-7. The two sizes took 8.93% and 8.30% less
time respectively in a rotating four-call working set.

Nsight Compute measured 3.11 GB of combined DRAM reads and writes in the
16 main residual-gradient launches at 4×. The pre-router and pre-attention
kernels used 128 and 136 registers per thread and reached 22.2% and 22.4%
occupancy. Neither recorded local-memory load or store sectors. These
counters exclude the trailing gain reductions.

## P3 · Routing

The repair kernel still constructs the same 16-entry candidate set and
returns four entries. When fewer than 16 entries exceed negative infinity,
the cutoff is known. A warp ballot skips the full 64-entry cutoff search.
The bitonic sort also skips the single comparison layer between the
16 valid entries and padding. It preserves all comparisons among valid
entries, including the equal-key swaps.

For the existing direct bins, source scatter initializes every original
slot. The target selection block recovers accepted proposal indices from
the low word of each ranked key, applies the moves and updates the loads.
An overflowing target must rebuild its full bin even when every proposal
fits its quota. This removes the final pass over every proposal. Quota
launches per update fell from 250.8 to 209.0 at 2× and 292.2 to 243.5 at
4×. Grouping atomic reservations by warp remained faster than individual
reservations.

On 44 and 50 saved repair rounds, result indices, expert loads and phases
matched the original segmented solver exactly. The isolated five-stage
path reduced quota time by 5.24% and 5.48%. In the full trace the larger
saving came from top-k. All ten updates at both sizes matched the per-layer
repair round counts from the corresponding control trace.

## Controls

Both arms use the same 92.16M-token control checkpoints, 512-token
sequences, per-sequence Sinkhorn, 15-sequence balancing groups, hybrid
NVFP4 expert forward, MXFP8 backward and attention, ordered combine,
inverse packing, SwiGLU recompute, full five-step Muon and AdamW.
The 2× run used seed 841 and GPU 1. The 4× run used seed 842 and GPU 0.
Both GPUs were RTX 5090s with Torch 2.15.0+cu132.

Each sample restored model weights, optimizer state and scales, then ran
six matched updates at LR 0.000035. Timing blocks were ABBABAAB, BAABABBA,
BAABABBA and ABBABAAB with four-second gaps. Separate single-update checks
on all twelve batches matched assignment hashes, repair rounds, losses
and correct predictions. The maximum relative change in gradient norm
was below 0.004%. The mean L2 distance between updated master weights
was 0.01134 at 2× and 0.00897 at 4×. Repeating the control produced
distances of 0.01282 and 0.00990.

The Systems replays used fixed weights on GPU 0 at 2× and GPU 1 at 4×.
Local scripts and raw reports are in `autotune_logs/seq-next-1221/p23/`.
The [numerical tests](../tests/test_sparse_sequence_kernels.py) include
simultaneous overflows, replay after changing proposals and an overflow
that fits its entire target quota. The [repair tests](../tests/test_sparse_stack_kernels.py)
compare tied and masked proposals with the full selection path.
