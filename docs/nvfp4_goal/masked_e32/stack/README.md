# Faster E32 masked-byte updates

[Fusing the shared and routed output with the residual](residual/README.md) reached 1.1999× AdamW and 1.1572× Muon with the same fusion on MXFP8. Adding RMSNorm cost or saved less than 0.1% in paired NVFP4 update time.

[Reusing the BF16 gradient](gradient_reuse/README.md) reached 1.200× with AdamW and 1.154× with Muon at 8K on seed 741. This eliminated two redundant conversions in all six blocks.

[Concurrent routing and shared SiTU with exact assignment counts](concurrent/README.md) reached 1.186–1.189× with AdamW and 1.147× with Muon at 8K. Earlier measurements below use the schedules described in their respective studies.

[Five-stage repair and zero-aware shared SiTU](bins/README.md) reduced complete NVFP4 updates by 0.14–0.16 ms over the input reuse schedule. The updated MXFP8 baseline uses the same routing optimization.

[Opt-in split-K for H512 dW](../../situ_sparsity/split_dw/README.md) accelerated backward by 6–15% in six compiled layer comparisons. E32 at 32K improved by 1.27% with AdamW and 0.43% with Muon plus AdamW. Reordered reductions changed the training histories.

**At 8K, the optimized NVFP4 model reached 1.147× MXFP8 with AdamW and 1.103× with Muon plus AdamW.** The comparison gives both precision paths the same embedding and optimizer improvements.

| Optimizer | Precision | Original → revised ms | Speedup | Revised forward | Revised backward | Revised optimizer |
|---|---|---:|---:|---:|---:|---:|
| AdamW | MXFP8 | 10.638 → 10.245 | 1.038× | 3.419 | 5.280 | 1.503 |
| AdamW | NVFP4 | 9.432 → 8.918 | 1.057× | 3.081 | 4.323 | 1.500 |
| Muon + AdamW | MXFP8 | 13.379 → 11.842 | 1.130× | 3.315 | 5.163 | 3.331 |
| Muon + AdamW | NVFP4 | 12.350 → 10.735 | 1.151× | 3.106 | 4.210 | 3.334 |

The 1.30× full-update target would require another 1.04 ms on AdamW and 1.63 ms on Muon at these MXFP8 times. The entire revised optimizer takes almost the same time at both precisions. Even removing that phase from both sides leaves the median forward and backward sums at about 1.18× and 1.16×.

## What changed

- Both paths reduce the tied embedding gradient in stable token order. NVFP4 also uses the [shared weight-gradient schedule](../jointdw1.json).
- The D512 Muon path batches equal-shaped projections across layers. O and shared down can share a batch. QKV still uses 64-row heads, gate and up are independent square matrices, and every original normalization boundary is preserved. The existing D1024 tall projection keeps its individual solve. The optimizer recipe is unchanged.
- With per-sample Sinkhorn, pooled QB and repair, QK RMSNorm and BF16 bidirectional attention fixed, all 524 updates of each arm reproduced the [corresponding seed-741 history](../per_sample/README.md). At steps 12, 140, 268, 396 and 524, the revised and original arms within each precision matched validation, RNG and optimizer tensors exactly. Every NVFP4 model used the registered backward in all six blocks.
- The paired experiment measures the combined change. The [earlier profile](../profile/README.md) used batch-wide Sinkhorn for the separate embedding and shared backward tests.

## Reproduce

Use the [E32 environment and data](../per_sample/protocol.md). Run each card independently. The [timing protocol](../../masked_e128/packing/README.md#reproduce) interleaves four arms here, preserving the order for every pair.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_masked_e32_updates 0 /tmp/fast0.json
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_masked_e32_updates 1 /tmp/fast1.json --grouped
python -m benchmarks.report_masked_updates
```

The report reads the archived [AdamW](fast0.json) and [Muon](fast1.json) records and checks the history prefixes, measurement order, selected shared schedule and speed estimates. [Phase percentiles and memory](latency.csv) · [Paired and pooled speed](pairs.csv)

## Token count at fixed E32 architecture

| Tokens | Optimizer | MXFP8 → NVFP4 ms | Paired speed | NVFP4 forward / backward / optimizer ms | Loss change |
|---|---|---:|---:|---:|---:|
| 8,192 | AdamW | 10.245 → 8.918 | 1.147× | 3.081 / 4.323 / 1.500 | +0.02144 |
| 16,384 | AdamW | 17.600 → 14.810 | 1.188× | 5.201 / 8.106 / 1.503 | +0.02917 |
| 32,768 | AdamW | 34.500 → 29.122 | 1.184× | 9.984 / 17.612 / 1.515 | +0.01631 |
| 8,192 | Muon + AdamW | 11.842 → 10.735 | 1.103× | 3.106 / 4.210 / 3.334 | +0.04110 |
| 16,384 | Muon + AdamW | 19.297 → 16.339 | 1.180× | 5.070 / 7.922 / 3.371 | +0.03626 |
| 32,768 | Muon + AdamW | 35.861 → 30.551 | 1.173× | 10.010 / 17.261 / 3.365 | +0.03307 |

The gap to 1.30× survives quadrupling batch size. The best relative results are at 16K on both boards. This transfers the 8K schedules to larger inputs with the general peak reduction in place of the 8K-only shortcut. Neither side was retuned. The opt-in Inductor pass now also recognizes 2,048 and 4,096 slots per expert. GPU replay checks covered changing assignments, weights, gradients, zero rows and identical RNG advancement against the generic backward at all four sizes from 4K to 32K.

For the larger pools, append `--tokens 16384` or `--tokens 32768` to both commands above and use new output paths. Only the two revised precision arms run. Native validation loss differences are NVFP4 minus MXFP8 at update 524 within each pair. Token counts and validation windows differ across batch sizes. This is a throughput screen with one seed.

[16K latency](16384/latency.csv) · [16K pairs](16384/pairs.csv) · [32K latency](32768/latency.csv) · [32K pairs](32768/pairs.csv)
