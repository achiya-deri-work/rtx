# Compact Sinkhorn history on two RTX 5090s

**The 1B MoE used 24.51–24.53 GiB with 51,200 tokens per update.** Replacing the saved Sinkhorn matrices freed about 2 GiB on top of the [earlier memory changes](../reuse/README.md). The whole step was within 1% of the control on each GPU.

## What changed

The fixed-sequence CuTe kernels can now save the original FP32 scores once, plus the log normalizer and rounded shift for each row and column at each iteration. Backward evaluates each derivative weight in registers from these values. The row derivative uses the previous column shift, initially zero. The column derivative uses the current row shift. Storing both the actual shift and the normalizer avoids trying to reverse a rounded subtraction.

This moves the exponentials used exclusively for backward from forward to backward. It adds no kernel launches, repeats no reductions and never materializes a full derivative matrix. The five iterations, per-sample balancing, pooled hard assignment and FP32 reductions are unchanged.

For N tokens, E experts, S samples and I iterations, the retained FP32 element count changes from `2 I N E` to `N E + 2 I (N + S E)`. Across 12 layers with 100 samples of length 512, E100 and top-4, [measured saves](saves.csv) fell from 2,343.75 MiB to 234.375 MiB of scores and 28.015 MiB of factors, an **88.8% reduction**. The training graph high-water mark fell from 14.936 to 12.903 GiB. [Allocator reservations](ledger.csv) vary slightly across processes.

## Matched whole-model measurements

Each arm resumed the same step-2,499 checkpoint for 100 updates at 2,048 tokens per expert with the same data, panel schedules, prepacked NVFP4 experts, MXFP8 attention and full Muon. GPU 0 ran full first and GPU 1 ran factors first. The figures below use the last 95 updates per process. Throughput uses mean wall time. Memory is device usage after replay.

| GPU | History | Used GiB | Free GiB | Median ms | p95 ms | p99 ms | Tokens/s | Final validation loss | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Full | 26.561 | 4.797 | 198.12 | 198.91 | 199.22 | 258,374 | 0.11082 | 96.633% |
| 0 | Factors | 24.511 | 6.848 | 197.72 | 198.41 | 198.63 | 258,918 | 0.11003 | 96.640% |
| 1 | Full | 26.522 | 4.836 | 192.91 | 194.37 | 194.67 | 265,219 | 0.10992 | 96.617% |
| 1 | Factors | 24.530 | 6.828 | 191.56 | 192.70 | 193.03 | 267,107 | 0.11040 | 96.584% |

All four initial routing and prediction signatures matched the archived control. All [288 routing checks](route_checks.csv) matched host-controlled execution of the corresponding stages. The [step samples](measurements.json.gz) show variation across training trajectories. These runs are too short to establish convergence or a reliable whole-model speedup.

## Isolated transport

Each phase used 32 interleaved CUDA event measurements per mode, each averaging 20 graph replays. The combined phase was timed directly. The figures exclude affinity construction, quota balancing and repair.

| GPU | Phase at E100, 51,200 tokens | Full µs | Factors µs | Speedup |
|---|---|---:|---:|---:|
| 0 | Forward | 206.54 | 133.13 | 1.55× |
| 0 | Backward | 292.01 | 257.20 | 1.14× |
| 0 | Combined | 501.49 | 411.24 | 1.22× |
| 1 | Forward | 199.91 | 128.83 | 1.55× |
| 1 | Backward | 286.46 | 248.36 | 1.15× |
| 1 | Combined | 489.79 | 398.58 | 1.23× |

E32 keeps its specialized column reduction. At 8K, 16K and 32K its backward alone slowed by 1–8% on [GPU 0](transport0.csv), while combined performance improved 4–9%. At 8K on [GPU 1](transport1.csv) the combined time was flat and backward took 18.43 µs versus 16.48 µs. Both files include the other measured shapes and tail timings.

## Reproduce

Use the [continuation recipe](../reuse/README.md#reproduce) with `--steps 100` and either `--sinkhorn-history full` or `--sinkhorn-history factors`. For fresh packed batch training, add `--sinkhorn-history factors` to `benchmarks.train_packed_batch`. Full remains the default. Unsupported fixed geometries use the existing generic implementation.

```bash
python -m benchmarks.benchmark_sinkhorn_factors transport.csv
python -m pytest -q tests/test_sinkhorn_factors.py tests/test_sequence_history.py \
  tests/test_sparse_sequence_routing.py tests/test_packed_batch.py tests/test_masked_routing.py
```

All 33 targeted tests passed. Coverage includes exact comparisons for scores, probabilities and gradients, an independent FP64 reference, and compiled CUDA graph replay with changing inputs, assignments, weights and router parameter gradients. The historical E32 report verifies the original measured kernel sources against its recorded hashes using [archived copies](../../../nvfp4_goal/masked_e32/stack/history/source/).
