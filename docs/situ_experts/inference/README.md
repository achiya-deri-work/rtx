# Small-pool SiTU inference

The D512 row-scaled path takes about 31 µs from 256 through 1,024 tokens.
At 256 tokens only one quarter of each physical tile carries useful rows.
All three sizes run the same padded projection shapes. Smaller row tiles
and packing static weights once are candidates for a future comparison.

| Tokens | D | Experts / k | Live / padded slots per expert | Control µs | Row µs | Row speedup | Square speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 512 | 32 / 4 | 32 / 128 | 32.83 | 30.74 | 1.067× | 1.066× |
| 512 | 512 | 32 / 4 | 64 / 128 | 32.85 | 30.74 | 1.068× | 1.066× |
| 1,024 | 512 | 32 / 4 | 128 / 128 | 34.83 | 30.73 | 1.133× | 1.095× |
| 2,048 | 512 | 32 / 4 | 256 / 256 | 38.95 | 34.85 | 1.118× | 1.087× |
| 1,536 | 768 | 36 / 6 | 256 / 256 | 51.22 | 49.18 | 1.042× | 1.043× |
| 3,072 | 768 | 36 / 6 | 512 / 512 | 69.76 | 67.67 | 1.031× | 1.015× |

Both controls use the existing fused SiTU NVFP4 forward with power-of-two
factors, identified as `fused_mx` by the training benchmark. No backward
runs in this study. The two candidates use current 4/6 scaling. Each
speedup is relative to the control on the same RTX 5090. The absolute
medians come from the [row comparison](row.json) on GPU 0. The
[square comparison](square.json) ran on GPU 1. The measurements cannot
rank the two weight layouts head to head.

Mean relative L2 output error against unquantized FP32 SiTU was
23.10% for the control, 21.35% for row and 24.36%
for square on these synthetic inputs. These are single-layer errors
for one seed per shape. Model accuracy requires separate evaluation.

## Method

Torch 2.15.0+cu132, seed 711, H128, fixed balanced routes and BF16 weights.
Fullgraph compilation ran under inference mode. Each replay includes
current maxima, dynamic packing, gather, projections, activation and
weighted combine. Routing decisions, shared experts and compilation are
outside the timing. The square kernel also writes the backward weight
layout. There is no prepacked-weight or autoregressive decode measurement.

Each arm used its fixed schedule without search. After warmup we measured
ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps.
Each sample timed 32 graph replays. Speedup is the reciprocal of the
median of the four within-group ratios of median latency B/A.
Graph outputs matched the uncaptured compiled calls exactly.

```bash
python -m benchmarks.compare_situ_inference row.json
python -m benchmarks.compare_situ_inference square.json --square-weights
```
