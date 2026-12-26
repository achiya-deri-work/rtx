# D512 O backward operand protocol

[Results](README.md) · [Underlying dX substitutions](../paths/protocol.md) · [Early MXFP8 O dX](../angle/protocol.md)

The masked-byte bidirectional encoder has six blocks, D512, eight attention heads, RMS prenorm, QK RMSNorm, FP32 rotary tables, BF16 attention and SiTU H1280. Each update sees 16 sequences of length 512 and 77 hidden targets per sequence. The tests use the original schedules in [plans.json](../../../d512/plans.json), initializations and masks for seeds 741–743, training shard, held data and optimizer recipes. GPU 0 runs AdamW. GPU 1 runs full Muon with AdamW on the remaining parameters. Each optimizer follows its own trajectory.

## Single-update interventions

The [operand replay](../../../../../../benchmarks/trace_out_operands.py) visits the same 25 pre-update states per seed as the [gradient trace](../trace/protocol.md). Each switch applies to the O projection in all six blocks. The reference keeps the same NVFP4 forward and uses MXFP8 backward for all four hidden linears. The additional MXFP8 O dX comparison is the O-only input-gradient substitution from the earlier factorial, with all other local derivative rules held NVFP4. None of the probes enter the native training trajectory.

Start each comparison from identical weights, optimizer state, batch and RNG. Check the native ordered history at all 1,500 steps, equal forward metrics, identical NVFP4 RNG positions and unchanged raw O and SiTU weight gradients in the last block. The earlier trace must match every native per-matrix statistic exactly. The V gradient in this study is the unscaled V projection weight gradient per head. The complete update includes global clipping, first moments, the five-step solver for Muon, weight decay and actual FP32 master changes.

The O input gradient is dA = dY W. The native path uses the unrotated MS-EDEN dY codes, stochastic E4M3 scale rounding and independent 4/6 weight fits along the output dimension. Decode the actual E2M1 values, physical E4M3 scales and outer factors. Compute a full FP32 product with TF32 disabled, then cast to BF16 at the same boundary. Restore dY, W, neither or both from the original BF16 tensors. The arm with both operands decoded controls for accumulation, final conversion and decoding differences. The benchmark uses extra operations for attribution.

Count norm ratios above 1.10 at steps 1, 2, 4, 8, 12, 16, 24, 32, 48 and 64. Each seed contributes 480 head instances. Select baseline spikes once. Report how many remain, how many new spikes occur elsewhere, the maximum over all instances, the ratio of pooled norms and the fraction of baseline squared disagreement on the selected instances. Late observations are the 11 sampled updates from 384 through 1,500 per seed. Pool squared norms across a region before computing relative errors, then take medians over observations. The MXFP8 comparison is a numerical reference, not an exact derivative oracle.

## Measuring and correcting mean error

The [mean interventions](../../../../../../benchmarks/trace_out_mean.py) keep both native NVFP4 backward GEMMs. For the first three choices, average dY minus decoded dY over 8,192, 512 or 64 consecutive tokens, multiply each vector by the original W in FP32, and add the result to each token in that group. The final choice, called target, uses one vector per sequence and avoids decoding. It subtracts the mean of the native O input gradient from the FP32 product of mean dY and W. This also corrects the sequence average of the weight and product errors. The output is rounded to BF16. The extra FP32 product is [16, 512] × [512, 512] per block. The implementation specializes to the fixed-length benchmark.

[Training](../../../../../../benchmarks/masked_out_mean.py) compares native MXFP8, standard NVFP4, target through all 1,500 steps and target through step 64 only. The early arm copies the full target state into an identically warmed native graph at step 64 and must match its scores there. The native NVFP4 and MXFP8 controls must reproduce the earlier complete training histories, validation results and final common readouts. The larger evaluation contains 157,696 additional targets and the smaller window contains 19,712. Each score averages the three seeds. The common evaluator uses MXFP8 for the four linears for every set of weights. No optimizer recipe changes.

The timing uses 12 additional warm updates after step 64. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement with four-second gaps. Each observation measures wall time for 89 complete updates, including the optimizer. Report the reciprocal median of group time ratios after taking within-group medians. Timings exclude compilation, validation, gaps and the first 76 updates. The early arm's timed section runs plain NVFP4. The setup memory field records incremental peak allocations during construction and the first 64 steps. These runs use original schedules without newer inline rounding or cache hints. Compare within these runs.

## Aggregation measurements

[Pack observer](../../../../../../benchmarks/measure_out_bias.py) copies the exact dY, E2M1 payload, scale bytes and tensor factor from O backward into persistent buffers during warmup and CUDA graph replay. Each probe sees six layers and checks the entire native training history. Repack dY without rotation to get the BF16 MS-EDEN scales before E4M3 rounding. Require every payload byte to match. No correction enters this trajectory.

The raw JSON axes are step, block, component and statistic. Components are original dY, pre-round reconstruction minus original, final minus pre-round reconstruction and final minus original. For each component x with shape [16,512,512], let S sum over the 512 tokens per sequence. Store five squared norms in order, summing across all remaining dimensions.

1. All token entries of x.
2. Per-sequence sums S.
3. The total over the 16 sequence sums.
4. The per-sequence sums restricted to the 77 masked tokens.
5. The corresponding sums over the other 435 tokens.

In [bias.csv](bias.csv), token and sum relative errors divide the final error norm by the signal norm for statistics 1 and 2. Gain is the ratio of those two relative errors, summed divided by tokenwise. Coherence divides statistic 2 by statistic 1 for the signal or the error. Shared fraction divides statistic 3 by 16 times statistic 2, which measures the energy fraction of the projection onto the constant vector along the batch axis. Payload and rounding fractions divide statistic 2 of each intermediate error by statistic 2 of the final error. Masked and other fractions divide statistics 4 and 5 by statistic 2 for the final error. The pairs of error components need not be orthogonal. These fractions are descriptive ratios and can exceed one.

## Reproduction

Use the [HOME environment](../trace/protocol.md) and an empty output directory. Set CUDA_VISIBLE_DEVICES=0 and opt=adamw on GPU 0, then CUDA_VISIBLE_DEVICES=1 and opt=muon on GPU 1. Run the first four commands per optimizer. Run the CPU report once after both finish.

```bash
python -P -m benchmarks.trace_out_operands "$opt" "$out"
python -P -m benchmarks.trace_out_mean "$opt" "$out"
python -P -m benchmarks.masked_out_mean "$opt" "$out"
python -P -m benchmarks.measure_out_bias "$opt" "$out"
python -P -m benchmarks.report_out_operands "$out"
```

[Report](../../../../../../benchmarks/report_out_operands.py) · [Tests](../../../../../../tests/test_out_operands.py)
