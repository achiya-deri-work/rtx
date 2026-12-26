# E32 gate/up weight gradient from BF16 input

**Retain the original packed input.** Removing its first quantization lowered synthetic gate/up dW error in all six draws. The matched runs showed no reliable improvement in validation. This CuTe implementation remains a benchmark experiment.

[Protocol](protocol.md) · [Timing and allocation](timing.csv) · [Per-seed comparisons](summary.csv) · [Every score](scores.csv) · [Earlier gradient substitutions](../gradients/README.md)

## Validation

The comparison uses the same six-layer decoder, expert Muon, initialization and examples as the [parent](../README.md) within each pool. These are changes from the original NVFP4 path over seeds 731–733. Late scores average steps 800, 900 and 1,000. Loss is in nats per byte and accuracy in percentage points.

| Tokens | Late loss ± paired SD | Late accuracy | Late common BF16 loss | Step 1,000 loss | Step 1,000 accuracy |
|---:|---:|---:|---:|---:|---:|
| 4,096 | +0.00195 ± 0.00195 | −0.031 | +0.00185 | +0.00101 | −0.084 |
| 8,192 | +0.00134 ± 0.00278 | −0.047 | +0.00116 | +0.00095 | +0.006 |

At 8K two seeds improved slightly and one worsened by 0.00454. At 4K late loss rose for all three. The earlier MXFP8 dW experiment changed the local derivatives, saved values and both projections together. This single substitution cannot identify the remaining source of that gain.

## Isolated expert layer

| Tokens | Gate/up dW relative L2, original → direct | Forward / full MXFP8 | Backward / full MXFP8 | Backward µs, original → direct | Full update µs, original → direct |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 24.31% → 22.71% | 1.452× | 1.179× | 72.91 → 73.66 | 364.64 → 363.82 |
| 8,192 | 24.33% → 22.71% | 1.445× | 1.450× | 121.24 → 123.47 | 441.66 → 442.01 |

The error column uses the first draw against the FP32 layer with gradients returned in input dtypes. At fixed inputs and randomness, forward, dX, down dW and the route gradient matched exactly on all draws. The [GPU tests](../../../../../../../../tests/test_situ_dw_source.py) also check the entire operand and scale grids for losslessly representable inputs. On the 8K device every forward and backward group cleared 1.35×. At 4K backward missed in all four groups. Each pool used a different HOME RTX 5090. The samples include full Muon and fixed assignments, excluding the router and shared expert. The MXFP8 comparison uses all six MXFP8 products.

Both NVFP4 arms used the same grouped optimizer and direct maxima. Timings report medians of 16 observations, with ratios computed within each group before taking the median. The interleaved order inserts four MXFP8 observations in each group. The BF16 input survives to backward via the joint graph. One BF16 token costs two bytes per channel against 2.25 bytes for four routed FP4 payloads with scales. The original X is already a resident input in this harness. Measured incremental live allocations after graph construction were identical for the two NVFP4 schedules at each size. These measurements do not establish a model peak-memory change.

## Reproduction

Run from the repository root with the same local byte cache, Torch 2.15 CUDA 13.2 environment and physical cards. The report can also use the archived recordings by omitting the path.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_dw_source "$out" --tokens 4096
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_dw_source "$out" --tokens 8192
python -m benchmarks.report_situ_dw_source "$out" --verify-data
```
