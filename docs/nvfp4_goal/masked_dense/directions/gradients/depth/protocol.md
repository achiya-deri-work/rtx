# Layer selection for SiTU precision in the masked D512 encoder

## Question and controls

At fixed weights, the [original gradient trace](../trace/README.md) put 58.7% of squared disagreement between the two implementations of the late Muon update in blocks 1 and 2. Test whether replacing the same two derivatives or changing the same pack kernels in blocks 1 and 2 improves validation more than doing so in blocks 5 and 6. Blocks are numbered from the embedding towards the head. Compare with changing all six blocks to distinguish concentration from an aggregate effect.

Use the [six-block encoder and data](../../protocol.md) throughout. There are 8,192 tokens per update, with RMS prenorm, QK RMSNorm, FP32 rotary tables, BF16 bidirectional attention, NVFP4 attention projections and SiTU width 1,280. The recipes retain global clipping at 1, FP32 master weights and either AdamW or the original Muon and AdamW split. Muon treats Q, K and V per head, and gate and up independently. Initialization, training data, masks, held windows, steps, schedule and RNG consumption are checked within seed. Keep the archived tuning plans fixed across the depth selections.

## Independent runs

[Trainer](../../../../../../benchmarks/masked_situ_depth.py) uses suffixes first, last and all for blocks 1–2, 5–6 and 1–6. Unselected blocks keep their original NVFP4 implementation. Each new arm is a separate 1,500-update run with each optimizer and seeds 741, 742 and 743.

| Prefix | Forward | Backward |
|---|---|---|
| nn | Original 4/6 pack | Native |
| mx | Native | MXFP8 SiTU dX and gate/up dW, native down dW |
| near | Six scales for X and gate/up weights | NVFP4 with new saves |
| joint | Same six scales | Same as near plus token balancing for down dW |

The mx intervention computes both sets of local derivatives, selecting one gradient per tensor. The higher-precision branch computes its own gate/up preactivations. Check first-step loss and accuracy against native. Use the [all-block gradient switch](../paths/README.md) for mx_all and the [six-scale trajectory](../grid/README.md) for near_all. Repeat the first 105 control steps, check all of them and the first two evaluations against the original and use the archived full control. The near and joint runs use the existing NVFP4 GEMMs and one MLP forward. The [token balance](../balance/README.md) rescales the two factors in the down weight gradient reciprocally before their rotation. Test that joint and near give identical output, dX and gate/up dW at fixed local input, incoming gradient and RNG.

Training loss, accuracy and pre-clip norm are recorded each step. The [trajectory table](trajectory.csv) contains gradient statistics over the interval ending at each validation step, paired validation loss on 19,712 targets and the change in the native versus common evaluator gap. The [scores](scores.csv) contain the final score on this window, mean of the last four checks and final score on a separate 157,696-target window. The common evaluator uses MXFP8 on the same learned weights for all arms. Loss deltas subtract native NVFP4 training under the corresponding evaluator. A lower loss counts as a win. Intermediate evaluations share models and data.

## One-step interventions

[Replay](../../../../../../benchmarks/trace_situ_depth.py) all 1,500 steps of each control exactly. At the same 25 sampled updates as the original trace, copy the full pre-update state and RNG into separate graph owners. Compare each gradient rule with MXFP8 backward on the same NVFP4 forward. Require identical initial parameters, forward loss and accuracy, and matched stochastic draw count across NVFP4-based arms. The reference computes its own MXFP8 backward. The control's raw gradient and FP32 master differences and, for Muon, Nesterov and Newton–Schulz differences must match the archived trace. Check that replacing derivatives only in the first two blocks leaves all later raw gradients bitwise unchanged. Clipping can still change their updates.

The mx rows are the same local interventions as in training. The save rows hold the returned forward value at native 4/6 and use all the saves of the near variant for differentiation. The both rows hold the same native value and use joint saves and backward. Require all raw gradients except down dW to agree between save and both at the same depth. Returning native values requires duplicating the local forward for these measurements. This isolates immediate backward effects and excludes subsequent changes in input distributions. Independent near and joint training uses the actual six-scale forward value.

Within a step and region sum squared norms and squared differences across logical matrices before taking square roots. Divide the norm of the difference by the corresponding MXFP8 backward reference norm. The [replay table](replay.csv) reports the median across seeds at the first step and across 33 observations for steps 384–1,500. Counts of smaller discrepancies compare paired observations with the native control. The 11 updates per seed are correlated. This comparison measures agreement with another implementation and cannot assign a fraction of the loss gap to a layer.

## Timing and reproduction

[Timing](../../../../../../benchmarks/verify_situ_depth.py) includes only the single-forward implementations alongside ordinary NVFP4 and MXFP8. On seed 741, run 12 warm updates and 16 samples of 32 complete updates per arm with four interleaved groups and four-second gaps. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or the complement. Check every recorded step against the corresponding independent run through update 524, including the controls. The ratio is the reciprocal median of the four group time ratios, each from within-group median wall times. Exclude compilation, validation and gaps. Memory is the incremental peak allocation during setup in the common process. A single seed per board gives an estimate of implementation cost.

Use the [trace environment](../trace/protocol.md) and a fresh shared output directory. Set opt to adamw on GPU 0 and muon on GPU 1. Run the first three commands for both optimizers in that order, with no concurrent work on each board during timing. Run the report once after both complete.

```bash
python -P -m benchmarks.masked_situ_depth "$opt" "$out"
python -P -m benchmarks.trace_situ_depth "$opt" "$out"
python -P -m benchmarks.verify_situ_depth "$opt" "$out"
python -P -m benchmarks.report_situ_depth --root "$out"
```

## How much does the CUDA random stream change a single update?

[Draw replay](../../../../../../benchmarks/trace_situ_draws.py) returns to exactly the same native model, optimizer, training batch and masks at steps 1, 12, 96, 384, 756, 1,128 and 1,500. Check the archived native comparison at each point. Repeat the MXFP8 backward reference on the fixed NVFP4 forward with a different random stream and require bitwise equality. For NVFP4 backward, use eight separate CUDA generator seeds per checkpoint. Check that every draw gives the same training loss and accuracy. Only the original control update advances the trajectory. The experiment varies all active random draws together, including signed rotations and stochastic rounding. It cannot identify their contributions separately.

For each gradient or update vector, write R for the fixed MXFP8 backward reference, Yᵢ for an NVFP4 draw and M for the sample mean of n = 8 draws. Compute at each state

- A = meanᵢ ‖Yᵢ − R‖²
- B = ‖M − R‖²
- V = n(A − B)/(n − 1)

Expanding the squares around M shows that V is the sum of the componentwise sample variances. Under independent, identically distributed draws its expectation is the part of the mean squared difference due to the random stream. A − V estimates the squared distance of the conditional mean from R. Retain negative estimates if they occur. The [per-state table](draws.csv) divides V by A to estimate the share that varies with the stream. This ratio of estimates can have finite-sample bias. The [summary](noise.csv) reports medians across seeds for step 1 and across 12 observations for the last four checkpoints. Single-draw RMS disagreement is √A/‖R‖. The mean of eight has disagreement √B/‖R‖. Average the actual post-solver update vectors for that field. Running the optimizer on a mean gradient would be a different operation.

Run the first command once for each optimizer, then the second once in total. Keep these replays separate from timing.

```bash
python -P -m benchmarks.trace_situ_draws "$opt" "$out"
python -P -m benchmarks.report_situ_draws --root "$out"
```
