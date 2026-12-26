# Does clipping outside the experts explain the E32 Muon gap?

[Paired results](summary.csv) · [All validation checks](scores.csv) · [Gradient measurements](norms.csv) · [Protocol](protocol.md)

**Keep the limit at 1.0.** Raising it after warmup removed nearly all clipping. At 8K the native loss gap grew on all three seeds. At 4K the changes varied in sign. Neither pool met the [decision rule](protocol.md).

Three-seed endpoint means follow. Loss is in nats per byte. The gap is NVFP4 loss minus MXFP8 loss. The optimizer and precision names describe the routed experts.

| Local tokens | Limit after step 100 | NVFP4 loss | MXFP8 loss | Gap | NVFP4 accuracy | MXFP8 accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1.0 | 0.96172 | 0.95672 | +0.00500 | 70.302% | 70.423% |
| 4,096 | 1.5 | 0.96152 | 0.95632 | +0.00520 | 70.291% | 70.362% |
| 8,192 | 1.0 | 0.89888 | 0.89440 | +0.00447 | 72.044% | 72.248% |
| 8,192 | 1.5 | 0.89992 | 0.89379 | +0.00612 | 71.991% | 72.243% |

At 8K, the change in the native gap was +0.00165 with a paired seed standard deviation of 0.00189. The three-checkpoint late mean widened by 0.00123. NVFP4 late loss increased on all three seeds. Evaluating both in BF16 still gave a +0.00160 change in the endpoint gap. At 4K, the native endpoint change was +0.00020 with a paired standard deviation of 0.00180. The late gap narrowed by 0.00029 because both models got worse and the MXFP8 control lost more.

All twelve 1,000-step runs reproduced their respective control up to and including the loss and norms at the first affected step, between updates 101 and 118. The step 100 model, gradients, optimizer, assignments, scores and RNG matched. All subsequent RNG checks passed. The six parameter-family sums reconstructed the squared norm on all 12,000 updates.

## What changed

The only change was the gradient norm limit for the AdamW parameters. It stayed at 1 for steps 1–100, then rose to 1.5. Every routed expert pair kept its original limit and five-step Muon update. The [unit-limit controls](../README.md) used the same 49M E32 decoder, GPU, optimizer groups, per-layer schedules, initialization and TinyStories windows. The experiment reuses the original three seeds per pool.

The code collects norms before clipping. The reported reduction is the mean over steps of one minus the applied gradient multiplier. AdamW then updates its moments. These measurements describe the gradients entering AdamW. The change in the actual parameter update can be different.

### Clipping after warmup

Counts cover steps 101–1,000 across three seeds, or 2,700 observations per row. Reduction is the mean percentage removed from the gradient by clipping, including steps with no clipping.

| Tokens | Routed format | Steps above 1.0 in control | Steps above 1.5 in trial | Control reduction | Trial reduction |
|---:|---|---:|---:|---:|---:|
| 4,096 | NVFP4 | 440 | 2 | 1.350% | 0.003% |
| 4,096 | MXFP8 | 445 | 1 | 1.348% | 0.002% |
| 8,192 | NVFP4 | 260 | 2 | 1.023% | 0.002% |
| 8,192 | MXFP8 | 291 | 4 | 1.056% | 0.040% |

### Parameter contributions

These are exploratory shares of squared gradient norm on steps 101–400 of the **1.5 runs** where the norm exceeded 1. Each seed contributes equally. The tied embedding and LM head form one parameter, so the two uses cannot be separated here.

| Tokens | Routed format | Embedding and head | QKV | Attention output | Shared expert | Norms and router |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | NVFP4 | 50.44% | 24.70% | 7.72% | 17.03% | 0.12% |
| 4,096 | MXFP8 | 50.31% | 24.87% | 7.71% | 16.99% | 0.12% |
| 8,192 | NVFP4 | 45.71% | 26.83% | 9.77% | 17.58% | 0.11% |
| 8,192 | MXFP8 | 45.70% | 27.18% | 9.71% | 17.30% | 0.12% |

On those recorded gradients, excluding the tied weight from the norm would leave 5 of 426 NVFP4 crossings at 4K and 7 of 282 at 8K. The corresponding MXFP8 counts were 5 of 415 and 13 of 263. This arithmetic describes a fixed set of gradients. A different clipping group would change the trajectory. The close similarity between formats and the threshold experiment give little evidence for blaming ordinary non-expert clipping for the precision gap.

## Reproduce

Use the [parent environment](../../../../../method.md) and run `bash docs/nvfp4_goal/directional/writeback/selection/decoder/muon/clip/reproduce.sh` on two idle HOME 5090s. The [driver](../../../../../../../../benchmarks/train_situ_bound_clip.py) loads the archived schedule for each layer and the original controls. It checks warmup trajectory equality, state at step 100, RNG and the squared norm decomposition. The [report](../../../../../../../../benchmarks/report_situ_bound_clip.py) computes paired effects by seed before summarizing. From the repository root, rebuild it with `PYTHONPATH="$PWD" python -P -m benchmarks.report_situ_bound_clip --verify-data`. Skip the last flag if the corpus is unavailable.
