# Where NVFP4 backward changes training

[E128 replay at 32K](masked_e128/gradients/README.md) reproduced the early V spike mechanism across three seeds. Switching O dX removed all 341 Muon crossings. Late V update disagreement fell from 32.1% to 30.1% with that switch and to 13.9% with V dW alone. The largest persistent differences appeared in the first block.

**The early V spike comes through the O input derivative. The sustained difference is directional, and Muon amplifies it.** In the six-block bidirectional E32 encoder, V and O both have higher relative update errors in the first two blocks. O is the more reliable attention target for loss. The largest immediate update errors occur in the experts.

## When the differences start

At initialization, both optimizers see a 13.2% relative difference in the raw hidden gradients when switching from MXFP8 backward to NVFP4 backward on the same NVFP4 forward. The first Muon update already differs by 108.3%, before any V head crosses the 1.10× threshold. Its length is 1.217× the reference. Restoring only routed expert dW brings the length ratio down to 1.019× and the difference to 59.0%. Restoring only O dX leaves them at 1.216× and 107.5%. The first AdamW update differs by 48.1% with a length ratio of 0.998×. [Initial updates](masked_e32/gradients/timeline.csv) · [Matched interventions](masked_e32/gradients/stages.csv)

By update 8 the Muon length ratio is down to 1.033×. Over updates 384–1,500 the median relative error is 18.60% before global clipping, 18.65% after clipping, 11.88% after Nesterov and 36.71% in the actual FP32 update. The median length ratio is 1.0011×. This distinguishes the transient expert magnitude change, the later V spike and the persistent change in update direction.

## Follow the gradient through O

For attention output A = P V and residual projection Y = A Wᵀ, the attention core receives dA = dY W. Then dV = Pᵀ dA. Backward computes the O weight gradient dW = dYᵀ A separately. Switching just dW leaves the path into V intact.

At fixed weights and batches, with the same NVFP4 forward, the V weight-gradient norm exceeded 1.10× the MXFP8 backward reference in 273 of 1,440 sampled Muon head observations through update 64. The first crossings were at update 16. At update 32, 104 of 144 heads crossed, with a maximum of 1.47×. Changing only O dX to MXFP8 removed every crossing, including the 237 AdamW crossings. Changing O dW left the counts unchanged. [Matched switches](masked_e32/projections/README.md) · [Head counts](masked_e32/gradients/spikes.csv)

Both absolute V norms were falling. From step 1 to 32 the reference fell from 0.543 to 0.106 and NVFP4 fell from 0.549 to 0.120. The discrepancy shrank more slowly, from 0.069 to 0.057. There were no crossings in 2,160 sampled head observations per optimizer from update 96 onward. At update 32, O's own raw gradient norm was 1.0004× the reference. The temporary excess at V does not require a large O weight gradient.

The [E32 sequence mean intervention](masked_e32/out_mean/README.md) kept both GEMMs in NVFP4. Correcting one sequence mean per O input gradient reduced Muon crossings from 273 to 1. With two-choice packing it reduced them from 163 to zero. Adding the correction to two-choice packing improved all 33 sampled late V Nesterov inputs but only 9 of the corresponding FP32 updates. The three Muon runs all had higher final loss.

## Follow the optimizer

The table compares two backward passes on each identical E32 state at steps 384–1,500. Values are median relative L2 differences over 33 paired observations. The Newton–Schulz columns replay the measured Nesterov inputs in FP32. The last column includes the actual optimizer and weight decay. [Raw and master measurements](masked_e32/gradients/stages.csv) · [Solver stages](masked_e32/v_weight/solver.csv)

| Weight | Raw gradient | Nesterov | Iteration 1 | Iteration 3 | Iteration 5 | FP32 master update |
|---|---:|---:|---:|---:|---:|---:|
| V | 17.25% | 12.48% | 12.38% | 20.17% | 33.80% | 34.05% |
| O | 17.45% | 11.19% | 10.73% | 16.31% | 32.64% | 32.84% |

The master update lengths were 0.999× and 1.006× the reference. Their cosines were 0.942 and 0.946. Across hidden matrices, direction accounted for 99.96% of the squared update discrepancy. Under AdamW, V and O updates differed by 6.47% and 6.73% on its own learned states. [Optimizer comparison](masked_e32/periods/README.md)

Why does FP32 reproduce this? Small singular directions receive a larger relative gain in the final iterations. In a [solver replay](masked_e32/v_weight/README.md#what-if-only-the-weak-directions-were-wrong), keeping only errors orthogonal to the leading left singular directions covering 99% of the reference energy reproduced 94.6% of squared V disagreement and 97.3% of O disagreement. That experiment measures sensitivity of the solve. It cannot say how much validation loss those directions cost.

## Locate the difference by depth

Median late Muon update error in the [six E32 blocks](masked_e32/gradients/blocks.csv) uses the same reference as above. Each column has its own denominator.

| Block | V | O | Shared SiTU | Routed SiTU |
|---|---:|---:|---:|---:|
| 1 | 51.0% | 42.3% | 58.8% | 55.0% |
| 2 | 41.3% | 39.7% | 51.3% | 51.5% |
| 3 | 32.4% | 35.0% | 41.1% | 36.4% |
| 4 | 23.8% | 28.5% | 34.5% | 19.3% |
| 5 | 20.0% | 25.1% | 29.8% | 16.8% |
| 6 | 21.3% | 23.7% | 31.1% | 22.5% |

O accounts for 56.9% of squared raw gradient error across the hidden matrices. Its share of the reference gradient energy is also large at 64.3%. Once Muon has scaled the updates, O accounts for only 2.2% of squared update error. The choice of measurement changes the apparent ranking of the projections.

A separate [local replay in blocks 1 and 2](masked_e32/activation_dw/README.md#the-actual-optimizer-confirms-the-local-mechanism) held other gradients at NVFP4 and used both original operands as the local dW reference. Preserving X in dW = dYᵀ X reduced Muon update differences from 45.0% to 19.0% at V and from 39.9% to 10.3% at O. Preserving dY instead left 42.2% and 38.9% despite giving smaller raw gradient errors. This identifies a sensitive operand under Muon. The reference and layers differ from the all-block comparison above.

## Check against training loss

The E32 training controls retain RMS prenorm, QK RMSNorm, per-sample Sinkhorn, pooled quotas and repair, BF16 attention and fixed optimizer settings. The three seeds see 12.288M positions each. On 157,696 held-out targets the Muon loss gap to MXFP8 was 0.01244 nats per target.

- **Timing matters.** Switching all backward to MXFP8 starting at step 65 recovered 74% of that gap. Switching only during the first 64 steps recovered 9%. The late switch hurt AdamW on average. [Time interventions](masked_e32/periods/README.md)
- **O matters more consistently than V.** Restoring O dW alone lowered mean Muon loss by 0.00271. Restoring V dW alone raised it by 0.00089. QK and O dW together lowered it by 0.00470. All three comparisons keep NVFP4 dX. [Weight-gradient interventions](masked_e32/v_weight/README.md)
- **Error share is a poor proxy for loss.** Routed experts contributed 78.7% of squared hidden update error. Switching only their dW to MXFP8 increased loss for all six optimizer and seed pairs. Switching all backward improved all six. [Joint effects](masked_e32/gradients/README.md)
- **The effect extends beyond MoE.** In [dense D512](masked_dense/directions/gradients/trace/README.md), the late Nesterov difference across hidden matrices was 12.9% and the master update difference was 37.8%. The [dense transfer test](selective_dx/README.md) checks a cheaper change to the gradient flowing back through QK and O on independent training seeds.

These results support keeping the optimizer settings fixed. The most informative comparison for a new precision policy is its paired validation loss under both optimizers, with a common forward evaluator as a check on inference rounding. Local solver agreement and clipping rates alone cannot select a training policy.

## Reproduce the selected intervention

The [experimental projection module](training_tuning/README.md#two-choice-projection-gradients) exposes two-choice fitting for the Q and K bands of QKV and all channels of O on the dX path. The forward, dW fitting rule and optimizer remain unchanged. Sequence correction stays off.

The [module replay](../../benchmarks/qualify_eden_dx_fit.py) on both HOME 5090s reproduced all 9,000 training readings, 30 intermediate evaluations, six final native scores and six final CUDA RNG states exactly under Torch 2.15. These are the same three seeds per optimizer as the [earlier loss study](masked_e32/out_mean/README.md). They verify the integration. The remaining average gaps to MXFP8 were 0.00616 nats per masked byte for AdamW and 0.00957 for Muon with AdamW.
