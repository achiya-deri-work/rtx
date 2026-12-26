# E32 graph selection in a six-block decoder

[Expert Muon at 4K and 8K](muon/README.md) compares the E32 precision gap under two matched optimizers. [Explore the paired trajectories](muon/index.html).

[Learning curves](index.html) · [Per-seed scores](scores.csv) · [Paired means and spread](summary.csv) · [Selections by block](selections.csv) · [Protocol](protocol.md)

The [isolated test](../README.md) used supplied routes. This test puts the selected graphs on the gradient path of a 49,106,700-parameter causal byte decoder. Every layer gets its own weights, optimizer state and graph buffers. Its router computes live top-four assignments over 32 experts. Training updates both the routed weights and the rest of the model, including the router. The graph receives the actual hidden states, route indices and weights, inverse mapping, and upstream derivatives. It returns the token and route gradients to autograd.

## Schedule checks

Both shapes started from the same cached plan, per-bank publication with direct maxima. Each layer compared the six resident graphs. The tuner kept the cached graph unless another plan improved median complete update time by more than 0.2% and won at least three of four groups.

| Tokens per step | GPU | Per-bank with direct maxima | Grouped with direct maxima | Grouped with restoration |
|---:|---:|---:|---:|---:|
| 4,096 | 0 | 2 | 4 | 0 |
| 8,192 | 1 | 1 | 0 | 5 |

These decisions come from the layer tuning pass. The [earlier confirmation](../resident.csv) used other allocations. The measured choices varied across layers, including layers with identical dimensions. Keep the graph that was measured. The following convergence test checks numerical equivalence. It does not establish a throughput margin for these specific decoder allocations.

## Learning

**The resident choices reproduced all six reference trajectories exactly.** The 18 runs completed 18,000 AdamW updates. Across the 6,000 selected and corresponding reference steps, every training loss, accuracy and gradient norm matched. All 60 paired checkpoints matched on gradient, route, parameter, optimizer, packed-operand and RNG hashes. All 120 native and common validation pairs matched too. The checks found no nonfinite records or delayed-scale range violations.

Three-seed means at step 1,000 follow. Loss is in nats per byte. Differences are NVFP4 minus MXFP8. The uncertainty column gives the sample standard deviation of the three paired loss differences.

| Tokens | View | NVFP4 loss | MXFP8 loss | Loss difference | SD | NVFP4 accuracy | MXFP8 accuracy |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | Native | 0.97670 | 0.97416 | +0.00254 | 0.00205 | 69.692% | 69.750% |
| 4,096 | Common BF16 | 0.97609 | 0.97411 | +0.00198 | 0.00237 | 69.715% | 69.765% |
| 8,192 | Native | 0.90876 | 0.91213 | −0.00337 | 0.00827 | 71.834% | 71.783% |
| 8,192 | Common BF16 | 0.90825 | 0.91182 | −0.00356 | 0.00823 | 71.853% | 71.783% |

At 4K, MXFP8 had lower native endpoint loss on all three seeds. At 8K the paired differences were +0.00298, −0.00036 and −0.01272. Seed 733 accounts for the apparent mean win. Leaving it out would give +0.00131. All three seeds remain in the report. The last three checkpoints averaged +0.00197 at 4K and −0.00231 at 8K. The evidence supports schedule equivalence on these runs. It is insufficient to rank the precisions at 8K.

Routed experts use NVFP4 in both passes or MXFP8 in both passes. QKV, output and shared SiTU stay MXFP8. The attention core stays BF16. All arms use RMS prenorm, QK normalization and FP32 rotary tables. The common view scores each model's own trained weights with BF16 projections and experts. The native view uses the formats used in training.

Each row compares equal steps and equal data within its pool. At 4K and 8K, the 1,000-step arms consume 4.096M and 8.192M targets respectively. The two pool sizes run on different 5090s with different validation batch counts in tokens. They cannot establish a causal effect of batch size. The [E128 margins](../../holdout/protocol.md) were calibrated for a different model and optimizer recipe.

## Reproduction

Run `bash docs/nvfp4_goal/directional/writeback/selection/decoder/reproduce.sh` at the project root on the two idle HOME cards in the [study environment](../../../method.md). Pass a cache directory from the [parent reproduction](../reproduce.sh) as the first argument to reuse a complete search. The script prints a fresh output directory. It trains all arms from scratch. Rebuild just the tables and interactive page from the compressed records with the commands below. Omit `--verify-data` when the local TinyStories file is unavailable.

```bash
export PYTHONPATH="$PWD"
python -P -m benchmarks.report_situ_bound --verify-data
python -P -m benchmarks.plot_situ_bound
```

The [driver](../../../../../../benchmarks/train_situ_bound.py) uses eager orchestration and explicit copies into the captured graphs. This makes the graph choice and optimizer checks observable. The selected NVFP4 arm retains the actual winning graph. An independent run uses the per-bank restoration graph with fresh state. Each captured routed update clips the two expert gradients together. All other gradients share one clip. Throughput and memory measurements for the globally clipped E128 trainer belong to the [separate matched study](../../holdout/README.md).
