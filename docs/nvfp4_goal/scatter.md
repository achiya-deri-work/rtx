# H128 balanced expert input scatter

[Kernel](../../rtx/kernels/situ_grouped_scatter.py) · [Scorecard with p50, p95 and p99](scatter_5060.csv) · [Packed inference](../inference.md#frozen-situ-experts)

## RTX 5090

[Complete scorecard](scatter_5090.csv) · [Previous NVFP4 vs grouped](scatter_5090_train.json) · [Full MXFP8 vs grouped NVFP4](scatter_5090_mx.json) · [Frozen NVFP4](scatter_5090_frozen.json)

On HOME GPU 0, the grouped schedule improved the training forward pass in all twelve groups against the previous scatter. The gains were smaller over a complete step. The two rightmost columns compare full dynamic training against MXFP8. All four groups agree on each pass or miss.

| Tokens | E × capacity | k | D | Frozen F vs old | Training F vs old | F+B vs old | F vs MXFP8 | B vs MXFP8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 128 × 256 | 4 | 768 | 1.023× | 1.033× | 1.018× | 0.984× | 1.787× |
| 7680 | 36 × 1280 | 6 | 768 | 1.041× | 1.023× | 1.008× | 1.277× | 1.584× |
| 8192 | 32 × 1024 | 4 | 512 | 1.002× | 1.021× | 1.003× | 1.162× | 1.142× |

At the median control times the 1.35× forward target requires another 51.8 µs at E128, 6.7 µs at E36 and 11.1 µs at E32. E32 backward also needs 24.3 µs. E128 will need changes to weight refresh or the expert GEMMs to close that large a gap. The frozen forward avoids the cost of preparing new weights, so its timings cannot count toward this training target.

The measurements substituted the candidate kernel during graph capture. The integrated version selects the same implementation via `grouped_scales=True` and `scatter_input=True`. Only full balanced H128 square layouts are eligible. Training first-hit revision 15 offers grouped scales in the opening alongside gather, with per-route writes retained for comparison. Frozen first-hit revision 2 also offers the candidate. Explicit training defaults keep per-route stores.

## RTX 5060 Laptop

The 1.35× training target still needs a faster **forward** on both sampled shapes. These are 8,192-token routed experts with current-step weight and activation scales, FP32 weighted combine, and MS-EDEN backward. Each arm starts from identical BF16 inputs and weights. MXFP8 uses MXFP8 projections in both passes. This is a [fresh measurement](scatter_5060_mx.json) using the existing schedule choices, without a laptop-specific search.

| E × capacity | k | D | F vs MXFP8 | B vs MXFP8 | Joint | F / B groups ≥1.35× |
|---|---:|---:|---:|---:|---:|---:|
| 128 × 256 | 4 | 768 | 1.043× | 1.616× | 1.367× | 0/4 · 4/4 |
| 32 × 1024 | 4 | 512 | 1.128× | 1.435× | 1.335× | 0/4 · 4/4 |

## Where the time went

The original kernel gives one warp 256 features from one token. All 32 lanes write packed values at each rank, then four lanes store scales for that destination. With top eight that means eight sparsely populated store instructions for the scales. The candidate first loads up to eight destinations in parallel. Each group of four lanes owns a destination and writes four words of scales. One instruction can serve all eight destinations. Each lane still participates in the packed value stores. The number of bytes, 4/6 decision, FP32 arithmetic and swizzled scale offsets are unchanged.

Compare [isolated scatter](scatter_5060_scatter2.json), [frozen forward](scatter_5060_layer2.json) and [dynamic training](scatter_5060_train.json) to the **previous NVFP4** implementation. The four-warp variant is held fixed across these shapes. The first column of speedups comes from a kernel screen with random permutations, while the complete layers use permutations that route tokens once to each of k disjoint sets of experts. The layer speedup cannot be reconstructed by scaling the isolated kernel time.

| Tokens | E | k | D | Scatter | Frozen F | Training F | Training F+B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 128 | 4 | 768 | 1.487× | 1.052× | 1.023× | 1.031× |
| 7680 | 36 | 6 | 768 | 1.864× | 1.026× | 0.984× | 1.007× |
| 8192 | 32 | 4 | 512 | 1.748× | 1.030× | 1.033× | 1.008× |
| 8192 | 64 | 8 | 1024 | 1.244× | 1.003× | — | — |
| 4096 | 32 | 4 | 512 | — | 0.920× | — | — |
| 2048 | 32 | 4 | 512 | 1.088× | — | — | — |

The 4K frozen group ratios span 0.75–1.46×. Desktop activity was present on the AC-powered WSL laptop. E128 is the only case with four wins out of four on both frozen forward and training forward. An [independent E128 replay through the registered operator](scatter_5060_repeat.json) gave 1.058× frozen forward, with all four groups above one again. No backward kernel changed. The frozen tuner can choose grouped stores on full, aligned balanced shapes with up to eight routes. Padded shapes retain gather. The training comparison substitutes the kernel inside an isolated benchmark process. Training defaults are unchanged.

## Controls

- Check the packed data, scales, equalization and row indices byte-for-byte against the existing kernel. Unit tests also exercise offset inputs and odd top-k.
- Check three new sets of inputs and assignments for each frozen graph. Match within eager and within compiled mode independently. The original mode-dependent peak division yields up to 0.00063 relative L2 between eager and compiled in this sample. Both scatter implementations matched exactly within each mode.
- Compare dynamic NVFP4 against the old path on three seeds. Check forward output, input, gate/up, down and route gradients, and CUDA RNG state for exact equality. Both precisions also pass the harness's FP32 reference screen.
- Use 16 measured blocks per arm. The kernel screen randomizes order with 64 replays each. The layer tests use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Each block contains 16 frozen forwards or 12 forward/backward pairs, including new stochastic draws. The layer score uses the reciprocal median of within-group time ratios. Router, shared experts and optimizer are excluded.

## Reproduction

From the checkout root, using one idle SM120 device and a fresh directory.

```bash
out=$(mktemp -d)
python -m benchmarks.probe_situ_scatter "$out/kernels.json"
python -m benchmarks.compare_situ_scatter "$out/frozen.json" 3 1 0 2 5
python -m benchmarks.compare_situ_scatter "$out/train.json" 3 1 0 --mode train
python -m benchmarks.compare_situ_scatter "$out/mx.json" 3 0 --mode mx
python -m benchmarks.report_situ_scatter "$out/rows.csv" "$out/frozen.json" "$out/train.json" "$out/mx.json"
```
