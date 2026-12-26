# Which changes to an NVFP4 update lower loss?

[Interactive comparison](index.html) · [Means and intervals](summary.csv) · [Seed estimates](seeds.csv) · [Prediction quality](prediction.csv) · [SiTU training follow-up](../situ_dw/README.md)

[Gate/up and down separately](parts/README.md) · [Reusing existing preactivations](saved/README.md) · [Improving gate/up scales](gate/README.md)

**At update 500, improving SiTU weight gradients helped all four seeds. Changing V and O forward together had a larger mean effect and more variation across seeds.** By update 2,800 neither was a reliable one-step improvement. One-step measurements show which changes influence a trained model immediately. Only separate training runs can show which changes improve the learned model.

## Measured changes

Take one actual optimizer step from an archived NVFP4 state. For the alternative step, substitute BF16 on the specified paths, keep the other paths in NVFP4, then evaluate both updated models with common BF16 linears on the same fresh data. The table gives the alternative minus the control, in **millionths of a nat per byte**. A negative value means lower loss. Parentheses give seeds improved out of four.

| BF16 substitution | After 500 | After 1,500 | After 2,800 |
|---|---:|---:|---:|
| V forward | −273 (3) | −56 (3) | +11 (0) |
| O forward | −129 (3) | −37 (3) | +8 (1) |
| V + O forward | −414 (3) | −75 (3) | +23 (0) |
| Q + K forward | +53 (0) | −3 (3) | +18 (1) |
| All attention projections forward | −319 (3) | −78 (3) | +28 (0) |
| All attention projection input gradients | −21 (4) | −16 (3) | +7 (1) |
| All attention projection weight gradients | −17 (3) | −7 (3) | +13 (0) |
| SiTU forward | −85 (2) | +7 (2) | 0 (2) |
| SiTU input gradient | +22 (1) | −64 (4) | −7 (3) |
| SiTU weight gradients | **−141 (4)** | **−35 (4)** | 0 (2) |
| All hidden linears in both passes | −603 (3) | −158 (4) | −14 (3) |

The exploratory paired 95% intervals for SiTU dW were [−185, −96], [−58, −13] and [−23, +23]. For V + O forward the corresponding intervals were [−1,006, +178], [−182, +32] and [−8, +53]. These estimates use the seed as the unit of replication. Four seeds and multiple comparisons limit their precision. Different steps have different probe and update batches. Avoid interpreting the time trend as a controlled effect of elapsed training alone.

### Joint V and O effects

The V + O forward change minus the two individual changes was −12, +17 and +3. All three intervals span zero. The strong interaction in [six-block training with explicit forward correction](../../../projection_direct/forward_correction/selective/README.md) did not recur clearly in these individual steps. The model depth, optimizer boundaries, correction algorithm and time horizon all differ. The earlier result cannot identify the source of this difference.

### Can we use gradient alignment to rank candidates?

For each paired update, take the common BF16 probe gradient at the **post-update NVFP4 control** and dot it with the alternative minus control visible parameter vector. This predicts how the common loss would change locally. It includes the actual rounding of the FP32 masters into model parameters. The measured loss additionally depends on nonlinear effects, the precision of the probe computation and the finite step size.

| Checkpoint | Sign agreement across 22 interventions | SiTU dW sign agreement | V + O forward sign agreement |
|---|---:|---:|---:|
| 500 | 81.5% | 96.9% | 87.5% |
| 1,500 | 69.3% | 65.6% | 78.1% |
| 2,800 | 58.4% | 43.8% | 59.4% |

These are descriptive fractions over 32 matched updates per intervention. They exclude the split control and derived interactions. The direction estimate is computed on the same probe data as the measured change. It is a diagnostic of a local approximation. It has no established predictive accuracy for a full training run.

At step 500, QK and V forward substitutions changed the full FP32 master step by comparable amounts, roughly one third of its L2 norm. They had opposite mean effects on probe loss. At 2,800, changing SiTU dW still changed the master step by about 21%, while its mean loss effect was near zero. The estimated standard deviation of that loss difference from changing just the rounding stream was 53 millionths of a nat. Local update error alone has little value as a selection rule here.

## Protocol

1. Reproduce the [four head-wise NVFP4 controls](../head_muon/README.md) on their original HOME RTX 5090s. Require identical initial state, every logged metric except timing, final parameter hash and RNG. Save all parameters, FP32 masters, logical Muon moments, fused AdamW steps and moments, and CUDA RNG after updates 500, 1,500 and 2,800. These are scratch snapshots. Each JSON record contains before and after digests for the original next update.
2. Restore each of the 12 states. Run the assigned next batch with its original RNG and require a bitwise match to the recorded next state including the optimizer and RNG. For each state use that batch plus three fresh training batches. Use two draws per batch. Every comparison restores all state and the starting RNG and must consume the same number of draws.
3. Reserve four other probe batches per checkpoint, 16,384 targets in total, from the unused middle of the TinyStories byte array. Keep their indices disjoint from the original training stream, the three fresh training batches, the final evaluation set and other checkpoints. Use identical windows across seeds. Measure all updated weights on each probe. Training batch size is 4,096 targets. Use the same five-step Muon and AdamW update, global gradient clipping and LR as training. Attention stays BF16 with RMS prenorm, QK norm and FP32 RoPE.
4. The 24 cases per batch and draw comprise the unmodified baseline, a split dX control, three interventions on each of seven groups and one all-BF16 reference. A forward swap changes the local output and retains the local NVFP4 derivative rule. An input-gradient swap changes dX with the incoming derivative held locally fixed. A weight-gradient swap changes only dW. SiTU swaps recompute the entire local BF16 function including its gate and up values. They cannot distinguish saved activation error from gradient arithmetic. Each substitution spans all 16 blocks. Downstream loss gradients and clipping are allowed to change.
5. For V or QK alone in dX, split the reduction into two partial products. Zero the opposite channels in the packed operand after computing full QKV scales. Sum the QK and V partials at a BF16 boundary. Compare V, QK and V + O dX to an otherwise identical split NVFP4 control. The V/O interaction subtracts this shared split effect. Relative parameter errors in the CSV always use the original unsplit NVFP4 step. All other loss differences use the original NVFP4 step.
6. Average draws and batches within a seed before estimating the mean and two-sided Student intervals. For each seed, estimate rounding variation using the root mean square of the paired draw differences divided by √2. Report the average over seeds. The batch and probe standard deviations in the seed CSV use the corresponding marginal means. All timings are excluded from the performance scorecard.

## Reproduce

Use the [study environment](../protocol.md), the local training corpus and about 6 GiB of free scratch. The snapshot directory should be private. The raw records have one file per seed and checkpoint.

```bash
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_tail_loss_products.py
states=$(mktemp -d)
for module in tail_step_states tail_step_loss; do
  CUDA_VISIBLE_DEVICES=0 python -m benchmarks.$module "$states" --shard 0 &
  a=$!
  CUDA_VISIBLE_DEVICES=1 python -m benchmarks.$module "$states" --shard 1 &
  b=$!
  wait "$a" && wait "$b" || exit 1
done
python -m benchmarks.report_tail_step_loss
python -m benchmarks.view_tail_step_loss
```

Rebuilding the interactive comparison also needs the companion SiTU study's windows CSV.
