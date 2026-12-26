# H128 expert costs after the register gate and direct gradient scatter

[Current schedules and reference checks](after_gate_configs.json) · [All kernel timings](after_gate.json)

The trace covers fixed balanced assignments, input dispatch, both expert projections, activation, output reduction and all backward gradients including the route weights. The router, shared expert and optimizer are outside the trace. Each entry is in µs on HOME GPU 0. The two spans come from 12 CUDA graph replays each. Each component sums kernel medians, so the columns need not add up to the span.

| Tokens / experts / top k / D | F span | Peak scan | Weight packs | B span | dY scatter | dY transpose | X + Z packs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 / 32 / 4 / 512 | 48.8 | 10.8 | 8.8 | 86.3 | 7.0 | 7.2 | 14.2 |
| 8192 / 32 / 4 / 512 | 78.0 | 16.0 | 9.0 | 151.4 | 20.2 | 13.1 | 27.3 |
| 7680 / 36 / 6 / 768 | 128.6 | 23.5 | 12.9 | 252.9 | 20.7 | 25.0 | 57.6 |
| 4096 / 64 / 8 / 1024 | 157.7 | 39.4 | 30.1 | 234.8 | 16.8 | 24.6 | 50.0 |
| 8192 / 128 / 4 / 768 | 194.3 | 66.1 | 47.9 | 225.7 | 21.6 | 19.1 | 39.9 |

The E128 forward weight work occupies 59% of the span. The [paired timings](../coverage.csv) put the gap at 50.3 µs. Removing even the entire pack would fall short at these timings. Weight scale production and reuse across the step have more potential than another gate variant. E32 backward presents a different problem. At 8K the two dY kernels and both operand packs take 60.6 µs together. The paired measurements need 17.2 µs back. Investigate eliminating reads across the four kernels.

## Two isolated screens

- [Scatter on GPU 1](widegrad1.json) and [GPU 0 repeat](widegrad0.json) tested grouped stores and wider lane loads. Fresh assignments and gradients at four magnitudes matched every output byte. Each median uses 12 samples of 24 replays. At E128 the apparent 8.26 → 6.22 µs BF16 improvement shrank to 8.26 → 8.18 µs on GPU 0. For FP32 input the gain appeared on GPU 0 alone. The repeated isolated timings also understate the in-layer cost, particularly for E32 at 8K. Keep the existing scatter.
- [Partner stores on GPU 0](store0b.json) tested two-word vector stores, four scale bytes per store, adjacent 64-slot blocks and combinations. Three changed inputs matched byte for byte. Each median uses 16 samples of 16 replays. The largest gain across ten X and Z cases was under 0.5%. No schedule change.

## Reproduction

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/after_gate" python -m benchmarks.profile_situ_h128 "$out/after_gate_configs.json" 5 0 1 6 3 --current
python -m benchmarks.report_situ_mx "$out/after_gate.sqlite" "$out/after_gate.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_situ_wide_dy "$out/widegrad1.json" 0 5 1 6 3
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_wide_dy "$out/widegrad0.json" 3 0
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_partner_store "$out/store0b.json" 5 0 1 6 3
```
