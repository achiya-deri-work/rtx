# D512 gate and up scale experiment

## Matched states

Start with the six [NVFP4 histories](../../protocol.md). Each uses six bidirectional blocks with RMS prenorm, QK RMSNorm, FP32 RoPE tables and BF16 attention. The sequence batch is 16 × 512 bytes and the SiTU projection maps width 512 to two sets of 1,280 channels. Keep the attention projections, down projection, optimizer and learning schedule fixed.

[Replay](../../../../../../benchmarks/screen_gate_grid.py) the same held batch after 0, 384, 756, 1,128 and 1,500 updates. At each block record its actual MLP input and incoming gradient. Check the unmodified pack against the production output, preactivation, packed values and scales bit for bit. Evaluate all 13 variants independently at the same local inputs. There are 2,340 rows including initialization. Each median in [grid.csv](grid.csv) excludes initialization and uses 72 observations per optimizer. These observations share states and data.

The [packer](../../../../../../benchmarks/dense_gate_grid.py) combines the errors for two lanes of eight values in FP32. For each 16-value group the original candidates divide the maximum absolute value by the outer factor and by 6 or 4, then round to E4M3. The upper grid also tries the next larger scale code for each. The near grid adds the adjacent smaller codes as well. Clamp offsets to positive codes 8 through 126. Select the lowest squared reconstruction error after rounding to E2M1. Preserve the first candidate on ties. Apply this search to X and the gate/up weight. All variants preserve the physical layout. The search adds work inside the two pack kernels.

The FP32 reference uses the original BF16 operands with TF32 disabled. The reported preactivation gain is the inner product with the reference divided by its squared norm. The other metrics are relative L2 errors. For the Jacobian, evaluate just the SiTU derivatives at the saved gate/up values. For dX and dG multiply those derivatives by the same FP32 gradient through down, then by the original gate/up weights or inputs in FP32. These two diagnostics isolate the derivative point. The output metric measures the full MLP including actual NVFP4 activation packing and down GEMM. Each ratio divides one error by its native counterpart before taking the median.

## Independent training

[Run](../../../../../../benchmarks/masked_gate_grid.py) each intervention in all six blocks with seeds 741–743 and AdamW or mixed Muon and AdamW. Repeat the first 105 updates and two evaluations of each control and require exact equality to its archived history. Use those original 1,500-step histories as the controls. The six interventions per pair each train for all 1,500 updates. All gradient GEMMs in the interventions stay NVFP4.

| Key | Change |
|---|---|
| nn | Original 4/6 search |
| gain | Multiply the native gate/up projection result by 1.006 |
| near | Six candidate scales, with the resulting saves used for backward |
| near_gain | Six candidates and a multiplier of 1.012 |
| near_pre | Replace only the saved point for the SiTU derivative with the near result |
| near_value | Return the near output while keeping all native backward saves |
| upper | Four candidate scales, with the resulting saves used for backward |

The constants came from rounded first-seed gain measurements. The two gain variants change the gate/up GEMM output factors without changing the pack factors or adding a gradient multiplier. The last two diagnostic switches with prefix `near_` and suffix `pre` or `value` compute both MLP forwards. At fixed input and upstream gradient, test that the value switch preserves every native gradient and the derivative switch preserves the output and down gradient. Later upstream gradients and weights may change.

Validate initialization, data, masks, RNG state, finite trajectories and optimizer state. Check the first loss and accuracy within each pair of identical forward rules. Evaluate native and common MXFP8 readouts on the original 19,712 masked targets after 12 updates and every 93 thereafter. The held score is the last evaluation and late averages the last four. The extra score uses another 157,696 targets at step 1,500. All loss deltas subtract the paired NVFP4 control. A win is a strictly lower loss.

## Timing and reproduction

[Time](../../../../../../benchmarks/verify_gate_grid.py) the single-forward variants against production NVFP4 and MXFP8 with the archived tuning plans. Every pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or the complement, with four seconds between groups. The isolated CUDA Graph samples average 16 forward and backward replays with event timing and check three inputs against analytical FP32. The full model uses seed 741, 12 initial updates and 32 updates per wall-time sample. Check exact replay against each arm's training history at 12, 140, 268, 396 and 524 updates. Exclude compilation, evaluation and gaps from throughput. Peak MiB is the incremental allocation peak during each arm's setup in a shared process.

Use the [trace environment](../trace/protocol.md) and one fresh output directory. On the original HOME boards run the first three commands with AdamW on GPU 0 and Muon on GPU 1, each in isolation on its board. Run the report once after both finish.

```bash
python -P -m benchmarks.screen_gate_grid "$opt" "$out"
python -P -m benchmarks.masked_gate_grid "$opt" "$out"
python -P -m benchmarks.verify_gate_grid "$opt" "$out"
python -P -m benchmarks.report_gate_grid --root "$out"
```
