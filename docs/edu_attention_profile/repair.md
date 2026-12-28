# Packed Edu 1B router repair

The flat E100 solver ran **1.330× faster** on replay. Training throughput
rose **2.19%** in a fresh, sequential comparison on RTX 5090 GPU 1.
All 36 fixed inputs produced exactly the original expert IDs in slot order,
including identical stopping rounds, 2,048 assignments per expert and
four distinct experts per token.

## Whole training steps

Both arms used the [post-attention recipe](README.md) at `fb0cd34` with
the local Edu harness and linear router. Each used the same initialization,
96 batch hashes, attention schedule and selected tuning plans. The faster
arm ran first. The control disabled only the new early selector. Timing
excludes compilation, validation and profiling. Wall time includes batch
preparation, forward, backward, optimizer and scalar reads.

| Mean over updates 17–96 | Original | Warp selector |
|---|---:|---:|
| Model incl. table refresh | 155.42 ms | 151.29 ms |
| Optimizer | 39.98 ms | 39.92 ms |
| GPU step | 195.40 ms | 191.21 ms |
| Wall time | 196.19 ms | 191.99 ms |
| Positions/s | 260,967 | 266,679 |
| Peak allocated memory | 17.39 GiB | 17.39 GiB |

The four 20-step windows gained 2.47%, 2.35%, 1.86% and 2.07%.
Training trajectories were not bitwise identical. Mean loss over the last
20 updates was 2.330 and 2.333 respectively. These short timings cannot
establish convergence or attribute the loss difference to routing.

Three additional traces per arm used the same p10, p50 and p90 attention
workloads as the previous profile. The earlier 10.56 ms conditional interval
varies with the assignments. The fresh control measured 9.28 ms. The rows
below are nested and should not be added.

| Mean across 12 layers per update | Original | Warp selector |
|---|---:|---:|
| Router including backward | 24.85 ms | 22.43 ms |
| Router forward | 18.85 ms | 16.43 ms |
| Assignment and repair after pricing | 11.82 ms | 9.40 ms |
| Interval inside the conditional graph without kernel records | 9.28 ms | 7.35 ms |

The profiler records the interval between a condition check and the first
visible body event. It includes repeated work and graph scheduling.
The three trace samples differ from the 80 timed batches. Their cost
difference should not be extrapolated to all updates.

## Exact replay

Captured all 12 layers at three updates in a separate run with the original
solver. The [benchmark](../../benchmarks/benchmark_edu_repair.py) times the
complete hard solve including copies, five price iterations and conditional
repair. Each timed sample covers five CUDA graph replays. Blocks alternate
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four seconds between
blocks. A is the original path and B is the integrated selector. Inputs are
copied before timing. The four block speedups were 1.327×, 1.331×, 1.331×
and 1.330×. Every layer improved.

| Update | Rounds, mean (range) | Original µs/layer | New µs/layer | Speedup | Retained mass, both |
|---|---:|---:|---:|---:|---:|
| 1 | 6.00 (6–6) | 1,046 | 832 | 1.258× | 100.00% |
| 32 | 10.42 (7–14) | 1,465 | 1,063 | 1.379× | 97.79% |
| 96 | 8.58 (6–14) | 1,277 | 955 | 1.338× | 90.07% |

Retained mass is the sum of the selected Sinkhorn scores divided by
the sum of greedy top-four scores, computed per matrix then averaged.
The first update has uniform scores. The lowest single layer at update 96
retained 85.57% in both arms. The assignment policy is unchanged.

## What changed

The original path built a full mask and selected 16 targets before using
the first four. The new CuTe kernel skips rows without an overloaded
source and performs four warp maximum reductions on eligible targets.
It pads 100 columns to 128 within the warp and excludes padding. Finite
ties and signed zeros fall back to the original radix and bitonic order.
Rounds 16 and later still use the original 16-way selection and diversity
rule. The default is limited to the flat native warp path for 51,200
tokens, 100 experts and top-4. Other geometries, pooled policies, price
iterations, Sinkhorn, quota decisions and gradients are unchanged.

In an unrolled 14-round replay at update 32, active rows fell from 32,890
to 2,122. The average visible cost of proposal generation and source
ordering fell from 52.65 to 13.60 µs per round. Quota work still took
about 44 µs, including about 21 µs for source and target selection.
That is the next place to reduce repair work. The unrolled trace excludes
conditional-graph scheduling and reproduced the original final IDs.

The initial screen covered the original selector, fused radix, skip-only,
maximum-only and combined selectors with 64, 128 and 256 threads.
128 threads won on all three snapshots. In a separate screen on updates
32 and 96, fixed quota bins took at least 1.50 ms per layer against 1.03 ms
with the existing quota stages. Larger register caches improved the best
sample by less than 1%. Neither change was adopted.

## Reproduction and measurements

Run `python -m benchmarks.benchmark_edu_repair --output replay.csv` on
SM120 for a synthetic check. To replay the local study, add
`--scores build/edu-repair/step{0,31,95}.pt` in Bash. These private
score snapshots are excluded from the repository. Snapshot and layer
indices in the CSV begin at zero. Each layer is indexed in plan capture
order. The A and B columns are mean microseconds per hard solve.

[All replay samples](repair_replay.csv) · [Training steps](repair_steps.csv) ·
[Trace totals](repair_traces.csv)
