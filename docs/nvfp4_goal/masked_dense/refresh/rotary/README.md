# D512 training with fused QKV gradient preparation

**Keep the existing path.** Folding QK gradient packing into inverse RoPE and QK RMSNorm backward changed AdamW throughput by +0.155% and −0.142% in opposite orders. Only four of eight fused groups reached the 1.30× full-update target. The two Muon comparisons gained 0.025% and 0.212% over separate NVFP4 preparation. The remaining gap is about 0.42 ms per update.

| Optimizer and run | MXFP8 ms | NVFP4 ms | Fused NVFP4 ms | Fused vs MXFP8 | Fused groups ≥1.30× |
|---|---:|---:|---:|---:|---:|
| AdamW [first](densefuse0.json) | 6.492 | 4.998 | 4.991 | 1.30084× | 2/4 |
| AdamW [reversed](denserepeat0.json) | 6.487 | 4.983 | 4.985 | 1.29988× | 2/4 |
| Muon with AdamW [first](densefuse1.json) | 8.186 | 6.740 | 6.732 | 1.21691× | 0/4 |
| Muon with AdamW [reversed](denserepeat1.json) | 8.190 | 6.736 | 6.711 | 1.21873× | 0/4 |

The six-block encoder uses 16 samples of 512 tokens, bidirectional attention, QK RMSNorm and FP32 RoPE. Both NVFP4 arms use [inline stochastic scale generation](../rounding/README.md). The fused arm uses the [one-tile E32 implementation](../../../masked_e32/stack/rotary/README.md) at all six QKV sites. V packing remains separate.

Each comparison uses seed 741 and an RTX 5090 per optimizer. Each arm reproduced all 524 archived training readings and five validation scores. Both NVFP4 paths also matched optimizer and RNG states at each validation. This checks replay on one seed. It leaves the precision gap unchanged.

The [latency table](updates.csv) reports median, p95 and p99 across 16 windows of 32 updates each. Ratios use paired wall-time medians in four interleaved groups with four seconds between groups. Timing includes the optimizer and excludes compilation and validation.

Run in the same Torch 2.15 environment from the repository root with the package on PYTHONPATH.

```bash
out=$(mktemp -d)
for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$i python -P -m benchmarks.compare_dense_rotary "$i" "$out/densefuse$i.json"
    CUDA_VISIBLE_DEVICES=$i python -P -m benchmarks.compare_dense_rotary "$i" "$out/denserepeat$i.json" --reverse
done
python -P -m benchmarks.report_dense_rotary "$out" --out "$out"
```
