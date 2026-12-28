# Packed Edu 1B after P0–P2

The [published revision](https://github.com/achiya-deri-work/rtx/commit/64b800c56ffd27f92383377e04d7dad83b6857f8)
averaged **271,954 positions/s** on RTX 5090 GPU 1. The [previous P2 run](../routed.md)
measured 271,928 positions/s. The difference was +0.01%.
This is a repeatability check of the combined changes.

## Steady training

The 96 updates matched the prior input and mask hashes, sequence pair counts,
initial state and selected schedules. The local FineWeb-Edu harness used a
single linear router via the BF16 projection and FP32 score transform.
It used the released RTX package in isolation. The trainer and dataset remain
local. The recipe uses per-sequence Sinkhorn, flat balanced assignment, E100
top four, 2,048 slots per expert, 12 layers, D1024, H256 and 16 attention heads
of width 64. NVFP4 expert and projection operands, MXFP8 attention, full
Muon and serial graph pool reuse were enabled.

| Updates 17–96 | Mean |
|---|---:|
| Forward and backward including table refresh | 147.656 ms |
| Optimizer | 39.835 ms |
| CUDA event step | 187.491 ms |
| Wall time including batch preparation and scalar reads | 188.267 ms |
| Peak allocated including setup | 17.37 GiB |
| Peak reserved including setup | 22.70 GiB |

The first 16 updates, compilation, tuning, validation and traces are outside
the timing interval. No checkpoint was written. There were zero expert repairs.
Mean training loss over updates 77–96 was 2.3202.
The short timing run cannot establish convergence.

## Time by component

The six CUDA activity traces cover a model and an optimizer pass at each
of p10, p50 and p90 attention work. Values are mean milliseconds summed
over all layers. Overlap is apportioned. Router time includes the
unattributed interval within each conditional repair graph. Remaining gaps
are reported separately. Trace and wall-time denominators differ.

| Component | Forward | Backward | Total | Share |
|---|---:|---:|---:|---:|
| Attention | 16.929 | 47.447 | 64.375 | 34.2% |
| Routed experts | 10.647 | 23.711 | 34.358 | 18.2% |
| Shared expert | 1.718 | 7.507 | 9.225 | 4.9% |
| Router | 16.229 | 6.006 | 22.235 | 11.8% |
| Residuals and FFN norm | 6.391 | 9.383 | 15.774 | 8.4% |
| Head and other | 0.264 | 0.338 | 0.601 | 0.3% |
| Optimizer | — | — | 38.559 | 20.5% |
| Gaps | — | — | 3.235 | 1.7% |
| Total | 52.177 | 94.392 | 188.363 | 100.0% |

The optimizer spent **19.29 ms** building and applying Gram polynomials
and **12.99 ms** on momentum and weight publication. The MXFP8 attention
backward core was the largest individual operation at **17.07 ms**.
The surrounding attention backward work accounted for another **30.38 ms**.
These timings include all layers. They give an upper bound on potential savings.

[Updates](updates.csv) · [Metrics](metrics.csv) · [Phases](phases.csv) ·
[Components](components.csv) · [Operations](operations.csv) · [Trace samples](samples.csv)

In the comparison CSVs, previous denotes the local P2 run and current
denotes the clean release. A positive saved time means the release was faster.
