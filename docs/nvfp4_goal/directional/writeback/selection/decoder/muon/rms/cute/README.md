# CuTe per-matrix Muon for E32

[Protocol and layout](protocol.md) · [Paired timings](timings.csv) · [Reference convergence](../exact/README.md) · [Why normalize each matrix?](../global/README.md)

**Use the fused CuTe publisher for the D512 H128 E32 per-matrix quality experiments.** On the 8K workload it adds 1.80% to routed layer time relative to the original shape rule. It saves 22.09% versus the earlier split implementation of the same math. The choice between training rules remains open for other shapes and longer runs.

## Training reproduction

The 49M TinyStories decoder on HOME used 4,096 tokens on GPU 0 and 8,192 on GPU 1, seeds 731–733 and both expert precisions. Each of the twelve 1,000-step runs matched the original per-matrix implementation exactly. This covers the logged training history and 120 held-out checkpoints including hashes for optimizer and model state, gradients, routes and random state. The auditor also checks the data, initialization and schedule identities. These reproductions add no independent seeds to the earlier learning results.

At 8K, per-matrix NVFP4 ends at 0.89074 validation loss and 72.336% accuracy versus 0.89888 and 72.044% with the shape rule. Per-matrix MXFP8 ends at 0.88237 and 72.512%. A gap remains between precisions.

## Paired timing results

Times are pooled medians in milliseconds across the six routed layers. Changes use the paired ratios. Positive changes indicate a cost.

| Tokens | Experts | Shape optimizer | CuTe RMS optimizer | Change | Shape joint | CuTe RMS joint | Change |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | NVFP4 | 1.508 | 1.558 | +3.34% | 2.188 | 2.239 | +2.30% |
| 8,192 | NVFP4 | 1.526 | 1.576 | +3.24% | 2.648 | 2.696 | +1.80% |
| 4,096 | MXFP8 | 1.459 | 1.535 | +5.16% | 2.322 | 2.399 | +3.32% |
| 8,192 | MXFP8 | 1.448 | 1.524 | +5.23% | 3.058 | 3.133 | +2.50% |

The shape rule won all four joint timing groups in each comparison. The 8K NVFP4 difference falls within the 2% timing screen. With identical per-matrix math, fused NVFP4 saved 2.80–2.92% of optimizer time and 1.54–1.87% of joint time over staging BF16, winning all eight joint timing groups. Versus the split reference, CuTe saved 32.70–33.67% of NVFP4 optimizer time and 25.80–26.23% of MXFP8 optimizer time. Additional CUDA memory reserved while capturing six optimizer graphs was 144 MiB for either CuTe path, 264 MiB for staged NVFP4 and 440–456 MiB for the split reference. This allocator statistic depends on capture order and excludes the rest of training.

The last pair compares the two precisions using the same per-matrix policy. Values are MXFP8 time divided by NVFP4 time.

| Tokens | Forward | Backward | Optimizer | Joint | Lowest F / B group |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 1.428× | 1.190× | 0.985× | 1.073× | 1.418× / 1.186× |
| 8,192 | 1.413× | 1.450× | 0.965× | 1.161× | 1.413× / 1.447× |

8K clears both 1.35× phase targets across all four groups. 4K misses backward. At 8K the NVFP4 optimizer costs 1.573 ms of 2.694 ms, limiting the overall speedup. The optimizer is only about 0.050 ms more expensive with explicit normalization, so the main expense is the existing Muon update.

## Implementation

The captured optimizer uses the five existing Newton–Schulz steps. The last BF16 application writes its direction into scratch. Each logical 128 × 512 gate or up and 512 × 128 down then has its own 16 FP32 partial sums of squares. They occupy 6 KiB across the 96 matrices in a block. The kernel follows the reduction order used by the reference on this Torch build. The publisher completes the reduction and applies the 0.2 target, the learning rate and decoupled weight decay to the FP32 master. Zero directions receive just the decay. The model copy rounds to BF16.

For MXFP8 the publisher writes the BF16 source used by the existing quantizer. The fused NVFP4 path keeps the rounded values on chip, fits independent forward and backward 4/6 grids and writes both packed operands. Peak collection uses the rounded model values. The update reads the previous outer scale and retains the range check for the next publication. The staged variant writes the BF16 model to scratch and launches the original encoder separately.

The E32 benchmark owns the policy and CUDA graph lifetimes. Both the shape rule and independent normalization use the same preselected expert schedules. They change the training math, so they must remain explicit optimizer choices. The trial uses the fixed 0.0003 LR and 0.1 decay. No public optimizer default changes.

## Timing scope

Each sample replays three sequences of all six routed layers. Layer inputs and balanced assignments are synthetic and fixed. Each layer performs forward, backward and its optimizer update, including weight publication. The timing excludes the router, shared experts, attention, token processing, other optimizers and graph setup. These numbers measure the routed layers alone. Restore the same parameters, optimizer state and RNG before each sample. The six layers use their recorded schedules at each token count. The measurements include both grouped and per-bank publication at 8K.

Four groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. Each group starts with an untimed warmup on both paths. Timings in the CSV are summed across the six layers and averaged across the three consecutive sequences. Each arm has 16 measurements. Speeds use the reciprocal of the median of the four within-group candidate-to-baseline latency ratios. The pooled medians and sample percentiles are descriptive. For a fixed precision, only the comparisons with the split reference and staged publication implement identical training math. Different precision and shape-rule comparisons quantify tradeoffs.

## Reproduction

Use the original two SM120 cards, CUDA 13.2, Torch 2.15, CuTe DSL 4.9 and the same TinyStories cache. Put the GPU benchmarking skill's scripts directory on PYTHONPATH for paired_bench. The report uses the archived measurements by default.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$HOME/.codex/skills/gpu-benchmarking/scripts"
out=$(mktemp -d)
for i in 0 1; do
  t=$((4096 * (i + 1)))
  CUDA_VISIBLE_DEVICES=$i python -P -m benchmarks.train_situ_muon_rms "$out" --tokens "$t"
  CUDA_VISIBLE_DEVICES=$i python -P -m benchmarks.compare_situ_muon_rms "$out" --tokens "$t"
done
python -P -m benchmarks.report_situ_muon_cute "$out" --verify-data
python -P -m pytest -q tests/test_situ_muon_rms_cute.py tests/test_situ_muon_cute_audit.py
```
