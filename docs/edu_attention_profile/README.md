# Packed Edu 1B training profiles

In the [3,000-step comparison](paired_rows/convergence/README.md), the new
attention backward and prenorm kernels reached **277,027 positions/s** on
one RTX 5090, up 1.84%. Packed validation loss finished at 0.29494 versus
0.29292. The runs shared the same initialization and all 3,000 batches.
This is a single-seed stability check.

## Short profiling runs

Each measurement below averages steps 17–96. The linked reports identify
the control, selected kernels and numerical checks for each change.

| Stage | Positions/s |
|---|---:|
| [Router repair](repair.md) | 266,679 |
| [QKV gradient preparation](inverse.md) | 268,715 |
| [Routed expert backward](routed.md) | 271,928 |
| [Clean repeat at 64b800c](release_64b800c/README.md) | 271,954 |
| [Exact Muon](muon/README.md) | 273,188 |
| [Attention backward and QKV prenorm](paired_rows/README.md) | 277,391 |

## Original attention backward comparison

On an RTX 5090, the post-attention recipe averaged **260,439 positions/s** over
80 steady updates. The previous attention path averaged **241,265**.
This repeats the [earlier timing](../edu_attention_backward.md) with
the arm order reversed. The two runs here were sequential on GPU 1.
GPU 0 was busy with a different job.

## Training throughput

| Unprofiled, updates 17–96 | Previous | Current |
|---|---:|---:|
| Model, including table refresh | 171.50 ms | 155.83 ms |
| Optimizer | 39.94 ms | 39.98 ms |
| Full GPU update | 211.44 ms | 195.82 ms |
| Wall time per update | 212.21 ms | 196.59 ms |
| Wall time p10–p90 | 210.34–213.88 ms | 195.12–197.98 ms |
| Peak allocated | 17.39 GiB | 17.39 GiB |
| Peak reserved | 23.30 GiB | 23.11 GiB |

Throughput improved **7.95%**. Four consecutive 20-update windows improved
8.46%, 7.75%, 7.96% and 7.62%. Timing includes host batch preparation,
the compiled model, optimizer and scalar reads. It excludes capture,
validation, checkpointing and profiling. All [96 batch hashes](updates.csv)
matched, as did the initial weights, masks and tuning records. The
refreshed cache changed measurement metadata while retaining the earlier
winning schedules. Both arms used the same refreshed plan file with SHA256
`321483ac2204c0c86b69d523344d66e96852501ccd2f1b59edde10959a360d60`.

This was the local FineWeb-Edu study at revision `fb0cd34` with the local
linear router and training harness. The 12-layer bidirectional encoder uses
D1024, 16 × 64 MXFP8 attention, NVFP4 projections and SiTU experts, a
100-expert top-4 layer with H256 routed and shared experts, and full Muon.
Each update has 51,200 positions, 100 sequence slots and 2,048 assignments
per routed expert. Both arms use global shared-input scaling and leave
the experimental expert residual fusion off. Only the attention path changes.
The control uses separate QKV gradients, a 4,608 launch bound and
`(2,9,2,29,1)`. The candidate uses direct writes, the actual 1,024 cap
and `(2,9,4,41,6)`. Neither path changes the sequence boundaries.

## Where the time goes

The three additional matched traces have 49.29M, 50.35M and 51.49M
attention pairs per head, sampled at p10, p50 and p90 of the next 256
batches. The current trace averages 195.98 ms. Overlapping events split
time equally. Gaps between model and optimizer captures are excluded.
Times below are milliseconds per update across all 12 layers.

| Component | Forward | Backward | Update | Total | Share |
|---|---:|---:|---:|---:|---:|
| Attention including projections and QKV prenorm | 16.97 | 48.87 | | 65.83 | 33.6% |
| Optimizer kernels | | | 38.69 | 38.69 | 19.7% |
| Routed experts | 10.63 | 26.01 | | 36.64 | 18.7% |
| Router including conditional interval | 20.11 | 6.01 | | 26.11 | 13.3% |
| Residuals and FFN norm | 6.40 | 9.39 | | 15.79 | 8.1% |
| Shared expert | 1.71 | 7.52 | | 9.23 | 4.7% |
| Head and other | 0.26 | 0.34 | | 0.61 | 0.3% |
| Remaining gaps | | | | 3.09 | 1.6% |

The router includes **10.56 ms without individual kernel records**
between the first condition check and the first visible loop-body event.
This pattern occurs once per layer in all six model traces, inside the
[conditional routing graph](../../rtx/_routing_graph.py). The interval
is charged to the enclosing operation. These traces cannot separate
repeated repair work, graph scheduling and idle time within it. Visible
router events account for another 15.56 ms. The optimizer's 2.25 ms of
unattributed intervals are in remaining gaps.

## What changed

| Backward operation | Previous ms | Current ms | Saved ms |
|---|---:|---:|---:|
| QKV gradient concatenation | 4.92 | 0.00 | 4.92 |
| Attention core | 20.77 | 17.09 | 3.68 |
| Inverse RoPE, QK norm and reductions | 6.89 | 5.70 | 1.19 |
| dO packing and delta | 4.07 | 3.66 | 0.41 |
| QKV gradient GEMMs | 8.54 | 7.42 | 1.12 |
| Routed gate/up input gradient GEMMs | 6.95 | 4.10 | 2.85 |

Attention forward and backward together fell from 78.88 to 65.83 ms.
The overall improvement also includes a change outside attention.
The first routed gate/up dX encountered in backward (layer 11)
averaged 521 versus 523 µs. The other 11 layers averaged 585 versus
325 µs. The launch count remained 16 panels per layer, and the generated
graph used the same expert operation settings. The traces establish the
timing change but do not identify its cause. Buffer addresses, cache
reuse and graph scheduling are candidates for a controlled follow-up.
Do not assume that gain transfers to a standalone expert.

## Next measurements

1. **Router repair.** Measure the loop count and elapsed time per layer
   alongside assignment quality. The 10.56 ms conditional interval is
   larger than the entire 4.21 ms of visible forward and backward Sinkhorn.
2. **Attention gradient preparation.** Inverse RoPE and QK normalization
   including reductions cost 5.70 ms. Packing the joined QKV gradient
   still costs 5.90 ms. Test partial fusion while preserving both
   quantization orientations and the existing rounding policy.
3. **Routed backward.** Isolate the unexplained dX timing change.
   Then target the 4.36 ms SiTU and route derivative followed by
   3.52 ms of gate/up gradient packing.
4. **Muon.** Gram and polynomial construction plus application consume
   19.43 ms. Momentum and weight publication consume 12.98 ms.
   Compare optimizations at fixed precision and update count.

These are measured costs, not forecasts of recoverable time. This pass
collected CUDA activity timings without hardware bandwidth or occupancy
counters. The last 20 training losses averaged 2.328 versus 2.314,
reversing the small difference in the prior timing run. Neither short
run establishes convergence.

[Phase totals](phases.csv) · [Component times](components.csv) ·
[All operations](operations.csv) · [Trace samples and event counts](samples.csv) ·
[Selected backward times by layer](layers.csv) · [Raw interval statistics](intervals.csv)
