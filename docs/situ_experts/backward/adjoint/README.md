# Wider SiTU derivatives for routed experts

See the [H128 follow-up](../h128/README.md) for updated schedules and a six-shape comparison.

The 1.35× backward target held at the median for both H256 cases against the
[previously selected MXFP8 controls](../optimized/README.md). H128 remains
below target. All arms run SiTU with NVFP4 forward. Only the new and previous
MS-EDEN arms use NVFP4 backward with the hidden route gradient.

## Routed path on RTX 5090

[GPU 1 measurements](mx.json) use the previous panel and K settings, including
[reverse X packing](../groups/README.md) at 30,720 tokens. Ratios above one favor
MS-EDEN. The shape column gives experts × capacity, top-k, model width and expert width.

| Tokens | Shape | MXFP8 control | MX B µs | New B µs | Forward | Backward | F+B |
|---:|---|---|---:|---:|---:|---:|---:|
| 4,096 | 32×512, k4, D512 H128 | fused_mx | 85.8 | 121.9 | 1.185× | 0.704× | 0.854× |
| 7,680 | 36×1280, k6, D768 H128 | fused_mx | 421.7 | 337.7 | 1.052× | 1.249× | 1.191× |
| 15,360 | 60×1024, k4, D768 H256 | amax | 881.6 | 632.6 | 0.988× | 1.392× | 1.246× |
| 30,720 | 60×2048, k4, D768 H256 | fused_mx | 1892.0 | 1191.8 | 1.088× | 1.589× | 1.406× |

[GPU 0 confirmation](confirm.json) at 15,360 tokens measured **1.356× backward**
and 1.223× joint against amax, the faster control. Backward ranged from 1.344×
to 1.360× across groups, so the margin is small. Against fused_mx the result was
1.422× backward and 1.276× joint.

## Isolating the implementation change

Only the derivative schedule changed within these pairs. [GPU 0](previous.json)
records the original plan and names both schedules under `ms`.
[GPU 1](repeat.json) records the new plan and names the old adjoint separately.

| Tokens | Previous → new | GPU 0 B µs | GPU 0 B | GPU 0 F+B | GPU 1 B | GPU 1 F+B |
|---:|---|---|---:|---:|---:|---:|
| 4,096 | `wide_refine` → `strips_wide` | 131.6 → 129.5 | 1.0168× | 1.0069× | 1.0171× | 1.0124× |
| 7,680 | `strips` → `strips_wide` | 364.9 → 351.4 | 1.0384× | 1.0287× | 1.0353× | 1.0262× |
| 15,360 | `wide_refine` → `wide_route` | 658.0 → 648.8 | 1.0134× | 1.0094× | 1.0142× | 1.0060× |
| 30,720 | `wide_refine` → `wide_route` | 1243.7 → 1214.9 | 1.0232× | 1.0148× | 1.0195× | 1.0148× |

The new schedule won 32 of 32 paired backward groups across both cards.

Peak incremental allocation was unchanged on GPU 0 except for the 4,096-token
case, where it rose 7.44 MiB. The split derivative materializes FP32 dHidden.
Keep the fused option when memory is tight. For speed alone, MXFP8 backward
still wins at that size.

### What changed

* H128 uses separate kernels for the dX and dW operands. The dX side loads
  16 FP32 gradients and 16 BF16 gate/up pairs per lane using aligned vector
  reads. The dW side transposes eight values per lane in shared memory. At
  7,680 tokens the [isolated screen](screen.json) cut dX preparation from
  33.87 to 24.71 µs and dW preparation from 30.69 to 24.74 µs. Combining both
  into one kernel after the projection took 63.77 µs versus 62.65 µs.
* H256 keeps the route derivative inside the projection kernel. Eight lanes
  reduce a 128-channel row. Each lane loads 16 packed values with one scale.
  The last two steps of the original FP32 reduction tree happen locally.
  Staging scale reuse and using two matrices per ldmatrix instruction brought
  the isolated fused kernel from 180.13 to 170.80 µs at 15K and 339.94 to
  314.37 µs at 30K. The screen records selected prototypes in microseconds.
* [Nsight Compute](counters.json) replayed isolated launches on GPU 1 with
  captured operands. At 15K the fused kernel went from 122,880 local load
  sectors and 122,880 local store sectors to zero for both. At 30K both
  counts fell from 245,760 to zero. Occupancy stayed near 35% with 96
  registers per thread. H128 dW shared store conflicts fell from 1.18M to
  403K while load conflicts rose from 4K to 381K. All timings above were
  collected outside the profiler.

### Validation and reproduction

The [eight-trial search per shape](tuning.json) chose `strips_wide` for H128
and `wide_route` for H256. All 32 trials reported zero relative L2 for the
output and four gradients. A second process recovered the same plans with
zero new trials. The search picked a 256-column dX panel at 15K. The paired
measurements kept 384 columns to isolate the derivative. Untuned schedules
and the default output-based route gradient are unchanged.

Both NVFP4 schedules matched exactly on three compiled replays with matched
random draws, changed inputs and a partially zero upstream gradient. This
checks the output and gradients for input, gate/up, down and route weights.
The MXFP8 comparison measures performance only. No convergence run was made.

Torch 2.15.0+cu132, CuTe DSL 4.9, fullgraph Inductor, separate CUDA graphs.
Each sample uses five forward/backward pairs. The four groups run ABBABAAB,
BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Times are pooled medians.
Speedup is the reciprocal of the median of four within-group candidate/control
time ratios using each arm's median. Fixed, shuffled balanced assignments
include gathers, combine and route-weight gradients. Routing decisions,
shared experts, optimizer and compilation are outside the measurement.

Run from the repository root on an idle GPU. Use separate output paths.

```sh
plans=docs/situ_experts/backward/adjoint/mx.json
python -m benchmarks.compare_situ_experts /tmp/situ-mx.json \
  --plans "$plans" --route-gradient hidden --control previous_best --memory
python -m benchmarks.compare_situ_experts /tmp/situ-adjoint.json \
  --plans "$plans" --route-gradient hidden --control previous_adjoint --memory
```

## Why the two H128 workloads differ

[GPU 1 Nsight Systems trace](h128_nodes.json), 12 graph replays per arm,
with the same plans as the GPU 1 comparison above. Times below sum per-node
medians in µs. Gaps and spans use medians of per-replay totals. The MXFP8
kernels group work differently, so compare combined preparation cost.
A zero means there was no separate kernel in that category.

| Backward work | 4K EDEN | 4K MX | 7,680 EDEN | 7,680 MX |
|---|---:|---:|---:|---:|
| Four GEMMs | 23.55 | 33.42 | 74.08 | 148.16 |
| Gradient preparation | 22.93 | 21.20 | 94.87 | 117.57 |
| Partner preparation and scale packing | 29.09 | 6.05 | 79.76 | 21.12 |
| Separate RNG, peaks and reductions | 14.16 | 0 | 21.39 | 0 |
| Derivatives and route gradient | 18.35 | 16.51 | 46.62 | 93.50 |
| dX combine | 4.10 | 3.71 | 12.80 | 37.79 |
| Gaps inside graph | 4.50 | 1.41 | 5.09 | 1.44 |
| Graph span | 116.91 | 82.29 | 334.87 | 419.81 |

The smaller graph has 26 EDEN kernels versus nine MX kernels. Eliminating
all EDEN gaps would save only 4.5 µs. The 128-CTA hidden and down dW grids
each have fewer CTAs than the 170 SMs on this card, but together cost only
9.63 µs. The larger shape has 360 hidden tiles and 216 down dW tiles.
Prioritize preparation and validate total time with forward included. The
event measurements above include costs outside the internal graph span.

To collect the trace, set `plans` as above and run

```sh
out=$(mktemp -d)
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/tiny" \
  python -m benchmarks.profile_situ_experts "$out/tiny.json" --mode timeline \
  --shapes 0 1 --arms eden fused_mx --plans "$plans"
python -m benchmarks.report_situ_experts "$out/tiny.sqlite" "$out/nodes.json"
```
