# Which part of routed SiTU changes learning under Muon?

[Interactive curves](index.html) · [Study design](protocol.md) · [Sensitivity by seed](sensitivity.csv) · [Paired validation](pairs.csv) · [Summary](summary.csv) · [Every checkpoint](scores.csv)

## Why the earlier decoder looked more sensitive to forward

Both studies used three seeds and 8,192 targets per update. The first two rows cover the same number of updates and targets. Each number is the mean increase in native validation loss in nats per byte when switching one direction from MXFP8 to NVFP4. Average over both settings of the opposite direction to split the total difference.

| Precision changes | Updates | Forward | Backward | Total |
|---|---|---:|---:|---:|
| Dense 32M, QKV, O and SiTU | 600 | +0.01416 | +0.00820 | +0.02235 |
| Sparse 49M, routed experts only | 600 | +0.00334 | +0.00386 | +0.00719 |
| Sparse 49M, routed experts only | 800–1,000 mean | +0.00044 | +0.00392 | +0.00436 |
| Sparse 49M, routed experts only | 1,000 | +0.00080 | +0.00367 | +0.00447 |

The [dense experiment](../../../../../../gradient_split/README.md) attributed 63% of its native gap to forward, or 57% with common BF16 evaluation. In a [separate dense test](../../../../../../forward_scope/README.md), QKV alone recovered 54% of the common loss improvement from raising all three forward paths to MXFP8. The E32 test keeps QKV, O and shared SiTU in MXFP8. It changes only the top-four routed experts in each block. The cohorts also differ in width, optimizer groups, seeds and GPU. The table cannot assign the difference between cohorts to any one of those changes.

The [four E32 paths](../directions/README.md) show why one percentage hides useful information. Averaged over steps 800, 900 and 1,000, **raising forward to MXFP8** lowered loss by 0.00219 with MXFP8 backward and raised it by 0.00132 with NVFP4 backward. Each direction held for all three seeds. Raising backward alone from all NVFP4 lowered loss by 0.00217. With MXFP8 backward already in place, raising forward recovered the other half of the gap. The mixed paths use surrogate derivatives. This comparison cannot establish why the two precision choices interact.

## Isolating expert gradients

**Start with the routed weight gradients that feed Muon.** This was the only single substitution that improved mean late loss and accuracy at both pool sizes. Keep the production precision defaults. The test measures a training effect and gives no estimate of the cost of a deployable implementation.

Each row switches only the indicated derivatives to MXFP8. Forward stays NVFP4. Values are paired changes from native NVFP4, averaged within seed over steps 800, 900 and 1,000 and then across seeds 731–733. Loss uses nats per byte and accuracy uses percentage points. The spread is the sample standard deviation of paired loss differences. The common evaluation uses BF16 on both sides.

| Tokens | MXFP8 gradients | Native loss ± SD | Seeds with lower loss | Common loss | Native accuracy |
|---:|---|---:|---:|---:|---:|
| 8,192 | Weight | −0.00209 ± 0.00253 | 2/3 | −0.00225 | +0.058 |
| 8,192 | Input | +0.00121 ± 0.00292 | 1/3 | +0.00116 | −0.049 |
| 8,192 | Route probability | +0.00035 ± 0.00130 | 2/3 | +0.00023 | −0.030 |
| 8,192 | All | −0.00217 ± 0.00191 | 3/3 | −0.00239 | +0.051 |
| 4,096 | Weight | −0.00400 ± 0.00294 | 3/3 | −0.00426 | +0.144 |
| 4,096 | Input | −0.00027 ± 0.00239 | 1/3 | −0.00037 | +0.015 |
| 4,096 | Route probability | +0.00057 ± 0.00061 | 0/3 | +0.00031 | +0.023 |
| 4,096 | All | −0.00164 ± 0.00215 | 2/3 | −0.00204 | +0.003 |

At 8K, changing only the weight gradients recovered 48% of the late gap to full MXFP8, close to the 50% recovered by changing all gradients. Seed 732 worsened by 0.00081 with the weight substitution. The **step 1,000** readout improved on all three seeds, with mean loss dropping from 0.89888 to 0.89683 and accuracy rising from 72.044% to 72.162%. Full MXFP8 reached 0.89440 and 72.248%.

At 4K, changing only the weight gradients recovered 82% of the late gap. At step 1,000 it improved loss on two seeds, with mean loss dropping from 0.96172 to 0.95774 and accuracy rising from 70.302% to 70.370%. Each pool ran on a separate 5090 and consumed a different number of tokens. Compare interventions within a pool. Three seeds give limited precision, and the one-at-a-time changes cannot be added together to infer a combined effect.

[A single-quantization follow-up](../source/README.md) reduced gate/up weight gradient error against the synthetic reference. Mean late validation loss rose in both pools. Keep using the forward-packed input.

## Checks and reproduction

The six-layer D512 decoder has 32 H128 routed experts and one shared H512 expert per layer. Full five-step Muon with Nesterov updates only the routed experts. AdamW updates all other parameters. The BF16 attention core, RMS prenorm, QK normalization and FP32 RoPE stay fixed. A common BF16 evaluation of the learned weights checks whether the difference persists after removing native evaluation precision.

Both expert paths see the current weights, activations, assignments, probabilities and incoming gradient. Only the NVFP4 output enters the residual. Each MXFP8 derivative uses its own saved operands. For the weight substitution the NVFP4 optimizer graph consumes the MXFP8 gate, up and down derivatives. For input and route substitutions the selected tensors flow through autograd to preceding layers or the router. These experiments include the choice of saved values and rounding. They duplicate work and cannot estimate production speed.

The 18 new runs completed 1,000 updates each. Four control replays reproduced 100 training steps, state, gradient and route hashes, and validation scores on seed 731. Both derivatives run even when one is discarded, so the RNG check uses the native NVFP4 progression throughout. All six seed and pool pairs passed initial weight and data checks. The report revalidated cold search, cache reuse and the per-layer schedule against the [original independent timing samples](../selections.csv). Ten of twelve selected schedules led the confirmation pass. The remaining two trailed by less than 0.10%.

Use an empty output directory. The first command requires the original 4K device and the second requires the original 8K device. The report defaults to the compressed records here. The optional data check needs the local TinyStories byte cache. Run from the repository root.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_bound_gradients "$out" --tokens 4096
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_bound_gradients "$out" --tokens 8192
python -m benchmarks.report_situ_bound_gradients "$out" --verify-data
python -m benchmarks.report_situ_bound_gradients --verify-data
python -m benchmarks.plot_situ_bound_gradients
```
