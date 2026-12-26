# Following gradient error through a bidirectional D512 encoder

The [matched gradient study](../protocol.md) defines the six-block model, 16 × 512 token batches, initialization, masks and both optimizer recipes. All arms keep RMS prenorm, QK RMSNorm, FP32 RoPE, BF16 bidirectional attention and NVFP4 projection outputs. The individual derivatives of a sublayer can be supplied by an MXFP8 implementation at the same input. In particular its SiTU derivative recomputes its own gate/up values. Each higher-precision intervention includes that implementation's saved activations. None of the duplicated paths are speed candidates.

## Independent learning runs

[Training](../../../../../../benchmarks/masked_gradient_paths.py) forks the two local gradient implementations at identical inputs and parameters. The forward output always comes from NVFP4. Both paths receive the same upstream gradient. Select a single derivative at each fork. Each choice applies to all six blocks.

| Arm | Derivatives switched to MXFP8 |
|---|---|
| nn | None |
| gate_up | SiTU gate and up dW |
| down | SiTU down dW |
| mlp_dx | SiTU input gradient |
| attention_dx | Input gradients of QKV and output projection |
| gate_up_dx | SiTU input gradient plus gate and up dW |

Each treatment trains independently for 1,500 updates with identical per-seed starting state, data and RNG progress. The controls must reproduce the first 105 updates and two evaluations exactly before borrowing their full histories. The primary endpoint is native loss in nats per masked target on 157,696 additional validation targets. Scores also include a common MXFP8 readout and the final four evaluations on the original window of 19,712 targets. Each optimizer has three seeds. Treat the comparisons as exploratory.

## Eight matched dX combinations

[Replay](../../../../../../benchmarks/trace_input_paths.py) tests all subsets of three changes to the input gradient at 25 sampled steps per seed. The switches are SiTU, O and QKV. All eight variants retain NVFP4 local weight gradients. The trained NVFP4 trajectory provides the parameters, optimizer state, RNG and next batch. The other replays have no effect on that trajectory. The original history must agree exactly through step 1,500. In the last block, SiTU dW must agree across all combinations, O dW can change only with SiTU dX, and QKV dW can change only with SiTU and O dX. The all-MXFP8-dX variant must match the all-MXFP8-backward tied embedding gradient.

The [propagation table](propagation.csv) contains two references. The reference named `all` uses MXFP8 dX and NVFP4 dW. It isolates propagation. The reference named `shadow` uses MXFP8 for both and retains a local dW discrepancy even after all three dX changes. Each estimate pools squared norms across the selected matrices and then takes the median relative L2 difference over the selected updates. The late window pools 11 steps from 384 to 1,500 across three seeds. The larger hidden set excludes the tied embedding and normalization weights.

For each update and role, let E(S) be the squared Frobenius difference from the specified reference when S is the set of dX replacements. Average the decrease E(S) − E(S ∪ {i}) over the six possible orders of adding the three replacements. Divide by E(∅) before averaging across observations. These Shapley contributions sum with the remaining error fraction to one. A contribution can be negative. They describe a numerical comparison of two backward rules and cannot allocate validation loss. All hidden gradients and FP32 updates of the unmodified arm against the second reference must match the [archived trace](../trace/protocol.md) exactly.

## Decomposing a local matrix product

[Operand probe](../../../../../../benchmarks/trace_situ_chain.py) measures the real packed operands at a fixed held batch on the original trajectories at steps 0, 384, 756, 1,128 and 1,500. The learned-state summaries exclude initialization. Block 0 in the two summary tables pools all six blocks. The calculation holds fixed the incoming BF16 gradient and compares with analytical FP32 local differentiation from the BF16 input and weights. The reference includes an FP32 recomputation of the gate/up values. This differs from the MXFP8 reference in the replay.

The probe undoes the signed rotation of each NVFP4 operand and checks that multiplying the decoded factors in the two coordinate systems agrees. Split the change to a bilinear product by averaging the two orders of replacing the operands.

    A'B' − AB = (A' − A)(B' + B)/2 + (A' + A)(B' − B)/2

For SiTU, apply this identity to the incoming gradient times the down weight, then to the elementwise product with the SiTU derivative. Carry these three changes through the original final contraction. Split the remaining change in that contraction between the packed derivative and its partner. The final residual includes matrix arithmetic and output rounding. For attention projections there is only one contraction. For each term T and total error E report the mean of ⟨T,E⟩ / ‖E‖². The terms account for correlations and can have negative contributions. Norms alone do not sum. The diagnostic uses fresh local rounding draws at a fixed seed and never reports their timings as training throughput.

## Isolating the derivative point

[BF16 preactivation experiment](../../../../../../benchmarks/masked_pre_derivative.py) adds one BF16 gate/up linear for the backward save and arranges its outputs in the paired 8 × 8 tile layout. The returned output and the packed SiTU activation for down dW remain native. The same NVFP4 gradient GEMMs consume a derivative computed at the BF16 projection result. Check the gate/up tile mapping independently and require exact forward, RNG and down gradient equality at fixed state. This intervention deliberately duplicates the projection and materializes a tensor. It isolates the derivative point without providing a fast implementation. The preactivation controls repeat the first 105 updates of each original run.

## Reproduction

Follow the [trace environment](../trace/protocol.md). On the original HOME workstation use GPU 0 with `opt=adamw` and GPU 1 with `opt=muon`. Use the same fresh output directory on both. Run each of the four GPU scripts for both optimizers, then run the report once.

```bash
python -P -m benchmarks.masked_gradient_paths "$opt" "$out"
python -P -m benchmarks.trace_input_paths "$opt" "$out"
python -P -m benchmarks.trace_situ_chain "$opt" "$out"
python -P -m benchmarks.masked_pre_derivative "$opt" "$out/pre"
python -P -m benchmarks.report_gradient_paths --root "$out"
```

The independent trajectories and input-gradient replays shared the cards. None of their wall times are performance measurements.
