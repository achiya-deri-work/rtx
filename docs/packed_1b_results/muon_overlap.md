# Overlapping FP32 momentum with the exact 1B Muon update

On HOME RTX 5090 GPU 1, the experimental schedule saved 3.54 ms per
training step on the [fused NVFP4 encoder](../packed_1b_overnight.md).
This was the initial pilot. The [integrated measurements](muon_schedule.md)
cover the later autotuned implementation and dense square solve. The
[evidence archive](muon_overlap.json.gz) contains timings, the serial
optimizer trace, Nsight Compute counters, checks and local pilot sources.

## Matched replay

| Wall time in ms, median / p95 / p99 | Serial | Overlap | Paired speedup |
|---|---|---|---:|
| Complete optimizer | 45.36 / 45.80 / 45.83 | 41.83 / 42.34 / 42.37 | 1.084× |
| Forward, backward and optimizer | 85.85 / 86.46 / 86.91 | 82.31 / 82.81 / 82.98 | 1.042× |

Both arms used the same captured encoder, original tuning plans and
12,800-token masked batch after five warm updates. Restore the same
weights, optimizer state, packed outputs and CUDA RNG before each sample.
State restore, validation and saves are outside the timer. Use four
groups ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between
groups. Each scope has 16 samples per arm. The speedup inverts the median
of the four within-group median latency ratios. Every group favored
overlap. The small sample makes tail estimates provisional.

One identical-gradient update gave byte-identical results for all 792
compared buffers, including masters, momentum, published payloads and
scales. Both the one- and two-matrix variants passed. No overflow repairs
occurred. This is a replay test, with no multi-step convergence claim.

## Serial cost

The 12 routed expert layers account for 36.57 ms of kernel time. Timing
comes from the training trace. Counter pairs below are gate/up and down
medians from a separate synthetic E100, H256, D1024 bank with the same
Gram schedules. Kernel replay used uncontrolled clocks and cache contents.
Percentages refer to tensor-pipe activity and DRAM throughput relative
to sustained peak. Each kernel family has between one and five launches
per orientation in the counter sample.

| Routed work | ms | Tensor % | DRAM % |
|---|---:|---:|---:|
| First four wide applications | 10.59 | 76 / 79 | 77 / 67 |
| Fresh symmetric products | 7.41 | 83 / 85 | 81 / 59 |
| Nesterov and BF16 lookahead | 7.24 | 0 / 0 | 87 / 87 |
| Final application, master update and packing | 6.83 | 32 / 31 | 81 / 73 |
| Square polynomial | 2.32 | 69 / 57 | 44 / 34 |
| Lookahead norms and normalization | 2.19 | — | — |

The global clipping pass runs separately before the expert update.
Momentum alone transfers 12 logical bytes per routed parameter, or
11.32 GB per update. It reads and writes FP32 momentum, reads the BF16
gradient and writes the BF16 lookahead. The five fresh Gram products
per matrix each compute ten 64 × 64 tiles out of sixteen. The 3,600
matrices therefore require about 1.51 TFLOP for these products alone.

## Schedule

Keep clipping, Nesterov, BF16 rounding, all five Newton–Schulz steps
and the two directional NVFP4 fits unchanged. Use separate lookahead
buffers for gate/up and down. After normalization, dispatch the next
bank's momentum in chunks of two logical matrices on a second stream.
Join before that bank's norm. Run the gate/up products in two groups
of 100 matrices each. Keep normalization and final publication at the
original bank size. Splitting the products keeps each group working on
50 MiB of input directions instead of 100 MiB.

On 12 synthetic layers a whole-bank overlap increased median time from
36.74 to 37.52 ms. In a second screen serial took 36.84 ms, two-matrix
overlap alone took 34.16 ms and adding the product split took 33.44 ms.
These screens use restored inputs and CUDA events. Only the combined
candidate received a full paired model timing.

For integration, benchmark complete bank sequences with the serial
fallback. Include chunk size, solve group size and normalization placement.
Check repeated replay, checkpoint restart, overflow repair, peak memory
and other shapes before changing dispatch. MXFP8 publication needs its
own measurement.
