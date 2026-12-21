# 303M Sequence expert panels and MXFP8 attention backward

[Paired timings and checks](sparse_sequence_panels.json) · [Previous profile](sparse_sequence_reprofile.md)

Both changes together reduced full update latency by **0.86% at 2×** and
**0.66% at 4×** in paired RTX 5090 replays. All four timing blocks favored
the new code at both sizes. Both changes fall inside the benchmark's 2%
tolerance for full updates. Sustained training throughput and convergence
have not been measured for this revision.

## Matched training graphs

GPU milliseconds per update. Kernel rows sum eight layers and average 12
updates per arm in separate ABBA profiler traces. Full updates include
the original five-step expert Muon and dense AdamW. They use unprofiled
six-update sample medians divided by six.

| Operation | 2× before | 2× after | 4× before | 4× after |
|---|---:|---:|---:|---:|
| Route weight gradient | 0.754 | 0.844 | 1.414 | 1.603 |
| Gather and pack dY and X | 1.199 | 0.927 | 2.467 | 1.945 |
| Both expert kernels | 1.953 | 1.770 | 3.880 | 3.548 |
| MXFP8 attention backward core | 1.548 | 1.526 | 3.092 | 3.037 |
| **Full update** | **32.911** | **32.618** | **55.516** | **55.146** |

### Expert backward

Computing all four route gradients per token preserved the results but
lost time. Instead, each layer processes 256 slots across all 60 experts
at a time. The route kernel checks the inverse map and writes the FP32
dot products. The packer immediately consumes these indices, dY and X,
then the next panel starts. This keeps the warp reduction order and
avoids a new buffer. The cost is 64 or 128 launches per update for
these two operations, up from 16. The route kernel slows down, while
the pair saves 9.3% at 2× and 8.6% at 4×.

The schedule applies only to full 1,024 or 2,048 slot panels with
width 768, top 4, expert width 256 and NVFP4 forward. Padded and
variable-capacity schedules retain their existing path.

### Attention backward

A 64-row KV tile took about 48% longer in the 4× screen. The retained
128-row schedule caches the sixteen Q and dO scale groups in warp
registers. It reloads K and V fragments from shared memory, keeps
transposed K in registers, and runs the warp-local dK product before
the block waits for dS. Arithmetic, scale formats and FP32 dQ atomics
stay the same.

Plan 33 is limited to full bidirectional sequences, 30 or 60 × 512,
12 heads of width 64, aligned statistics and no gain correction.
Unsupported layouts use the previous fallback. Dynamic shared memory
rose from 21,376 to 29,568 bytes. Registers fell from 246 to 224 per
thread. Both versions still fit one eight-warp block per SM.

## Focused counters

One Nsight Compute pass over the three affected kernels on each GPU,
matched by name, grid and block against Nsight Systems. The 2× trace
contained 72 matching launches per update and the 4× trace contained 136.
The assignment hashes, repair rounds, losses and hit counts matched
the previous profile. DRAM volumes are decimal GB per update.

| Counter | 2× before | 2× after | 4× before | 4× after |
|---|---:|---:|---:|---:|
| Expert pair reads | 1.658 | 1.369 | 3.430 | 2.723 |
| Expert pair reads + writes | 2.770 | 2.513 | 5.763 | 5.025 |
| Attention core reads + writes | 1.543 | 1.539 | 3.084 | 3.079 |
| Attention active tensor cycles | 33.0% | 33.3% | 34.5% | 35.1% |
| Attention occupancy | 16.4% | 16.4% | 16.4% | 16.4% |

At 4× the packer's reads fell from 1.151 to 0.431 GB. The route kernel
still reads about 2.29 GB. The pair is the more reliable comparison
because cache writebacks can cross launch boundaries. All three kernels
recorded zero local-memory load and store sectors. The counters show
little change in attention occupancy or traffic.

## Controls and checks

The A arm used the [previous backward schedules](sparse_sequence_backward.md) at `ecdd05b`.
B used the expert panels and revised attention plan. Both arms started
from the same 92.16M-token checkpoint for each size, with ordered combine,
inverse packing and SwiGLU recompute enabled. We reset weights, optimizer
state and scales before each sample, then ran six identical batches
at learning rate 0.000035. Paired timings used GPU 1 for 2× and GPU 0 for
4× with Torch 2.15.0+cu132. The timing blocks ran ABBABAAB, BAABABBA,
BAABABBA and ABBABAAB with four-second gaps. Percentage changes use
paired ratios. The separate counter replays used GPU 0 for 2× and GPU 1
for 4× at fixed weights, matching the earlier hardware assignments.

- The expert checks compare checked indices, route dots and all six
  payload and scale buffers byte for byte, including invalid slots.
- The isolated attention comparison matched dK and dV exactly. Relative
  L2 error in dQ was at most 1.42e-8 with FP32 atomic reductions.
- All twelve single-update checks matched assignments, repair rounds,
  loss and correct predictions. Gradient norms differed by at most
  0.0049%. Master updates varied between repeats of the control as well.
  Mean L2 distances between updated master weights were 0.0112 for
  control repeats and 0.0123 across arms at 2×, and 0.0082 and 0.0096
  at 4×.

The [evidence file](sparse_sequence_panels.json) contains the isolated
timings, expert-only replays, combined replays and focused counters.
Replay timing samples cover six updates each. Local harnesses and raw
reports are in `autotune_logs/seq-next-1221/p01/`. The [schedule and
numerical tests](../tests/test_sparse_sequence_kernels.py) cover the
optimized shapes and fallback paths.
