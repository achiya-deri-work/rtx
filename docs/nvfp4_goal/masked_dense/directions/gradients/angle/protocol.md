# D512 gradient direction and early V spikes

[Results](README.md) · [Matched-state protocol](../trace/protocol.md) · [Backward switches](../paths/protocol.md) · [Rounding and signs](../streams/protocol.md)

Each optimizer uses seeds 741–743 on the six-block bidirectional masked-byte encoder. Each of 1,500 updates processes 16 × 512 positions with 77 hidden targets per sequence. The data, RMS prenorm, QK RMSNorm, FP32 rotary tables, BF16 attention core, fresh BF16 source weights, optimizer settings and gradient clipping stay fixed. Muon uses five Newton–Schulz iterations, separate QKV heads and separate gate and up matrices. AdamW handles the other parameters. The AdamW-only experiment uses its own original recipe.

## Where the early spikes enter

Reuse the [eight input-gradient substitutions](../paths/README.md) on identical NVFP4 training states. For every V head in every layer at sampled steps 1, 2, 4, 8, 12, 16, 24, 32, 48 and 64, compare unscaled weight gradients against MXFP8 backward with the same NVFP4 forward. Flag the instance when the all-NVFP4 norm exceeds 1.10 times that reference. Keep this selection fixed across interventions. Also count any new crossings outside it. Norm ratios pool squared norms before taking the square root. The error fraction divides the sum of squared deviations from the reference by the same sum for native NVFP4, within the selection. The three Shapley shares allocate reductions in that sum across the six orders of changing SiTU, O and QKV dX. Interactions can yield a negative contribution. All eight arms retain NVFP4 dW.

[Early intervention](../../../../../../benchmarks/masked_early_out_dx.py) trains independently from initialization. Only the gradient returned by the O linear to attention changes to MXFP8 for updates 1–64. The experimental graph computes both derivatives and selects the required outputs. At 64, the native control must match its archived prefix. Copy the intervention's full parameter and optimizer state into that native graph at the same step and RNG position. Check exact validation agreement before continuing in NVFP4 to step 1,500. This changes the entire O input gradient in all six layers throughout warmup and does not isolate individual outliers. There is no timing claim for this diagnostic.

## Angular choice

[CuTe code](../../../../../../benchmarks/situ_angle.py) uses a 16-element vector x in registers. With m = max |x| and u = x/m, generate E2M1 payloads q by saturating round-to-nearest-even of d u. The two-choice grid tries d = 6 then 4. Select the largest (u·q)² / (q·q) by cross multiplication. Keep the first candidate on ties. The MS-EDEN correction gives s = m (u·u)/(u·q). For nonzero x in exact arithmetic this gives x·(sq) = ‖x‖², hence

    ‖x − sq‖² = ‖x‖² (1/cos²(x,q) − 1).

This optimizes reconstruction over the candidates before BF16 and E4M3 scale rounding. Use a reciprocal denominator floor of 2⁻¹²⁰, returning zero scale for zero dot product. The identity assumes the floor is inactive. The control builds codes using a truncated producer scale based on m/6. Changing to this search also changes the normalization and accumulation order. The forward 4/6 quantizer is untouched. The experiment adds no global tensor, reduction pass or GEMM.

[Local screen](../../../../../../benchmarks/screen_situ_angle.py) samples all SiTU blocks on the same validation batch before training and after 384, 756, 1,128 and 1,500 steps. Hold the input, incoming derivative, parameter values, saved forward state and random stream fixed. Compute the analytic FP32 SiTU derivatives at uncompressed preactivations with TF32 disabled. This includes the discrepancy from using the compressed forward state in backward. Summaries use the 72 learned observations per optimizer. The angular statistic is the median paired reduction in 1 − cosine. A third candidate at 5.25 adds little in this local test.

[Training](../../../../../../benchmarks/masked_situ_angle.py) compares seven complete graphs. The nearest threshold affects only SiTU E4M3 gradient scales. Projection gradient scales retain stochastic rounding throughout. Both families use the modified payload choice unless explicitly isolated. SiTU retains fresh RHT16 signs. QKV and O use the shared unrotated gradient producer. [Isolation](../../../../../../benchmarks/isolate_situ_angle.py) changes only one family at a time on top of nearest. It validates the producer selections, holds CUDA RNG consumption fixed and repeats both controls through update 524 before finishing the new arms independently. All 18 main control histories must reproduce every archived training step.

[Single updates](../../../../../../benchmarks/trace_situ_angle.py) replay the five NVFP4 packing options on identical native states at the 25 previously sampled steps. The modified graph owners warm for 12 steps to capture all producers. Restore original weights and reset optimizer state and RNG before the first comparison. Later comparisons restore the native pre-update state. Only the native trajectory advances between samples. Each comparison must match the reference forward loss and accuracy. Verify exact FP32 Muon master updates by recomputing the solver. The report checks every native statistic against the original trace. Summaries pool 11 late updates per seed from step 384 onward.

## Evaluation and timing

The native and common MXFP8 readouts score 157,696 separate validation targets. The smaller window contains 19,712 targets. Report mean final scores over seeds and retain individual values. The late change for the early intervention averages the last four paired checks on the smaller window. Each comparison reuses one shard and the same seeds.

Each timing group takes four measurements per variant. Every pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement with four seconds between groups. Use the reciprocal median of group time ratios after taking median time within each group. Main training timings cover 93 updates per measurement after 12 warm updates. Isolation uses 32. Compilation, validation and gaps are excluded. Peak bytes are incremental allocation during arm setup. [Layer timings](../../../../../../benchmarks/verify_situ_angle.py) use separate forward and backward CUDA graphs, 16 replays per measurement, three changing inputs and a FP32 oracle. The isolated measurements use synthetic gradients and one fixed schedule per format. They do not measure projection performance.

## Reproduction

Use the [trace environment](../trace/protocol.md) and a fresh output directory. Set CUDA_VISIBLE_DEVICES=0 for adamw and 1 for muon. Run these commands once per optimizer and the report after both finish.

```bash
python -P -m benchmarks.screen_situ_angle "$opt" "$out"
python -P -m benchmarks.masked_situ_angle "$opt" "$out"
python -P -m benchmarks.isolate_situ_angle "$opt" "$out"
python -P -m benchmarks.trace_situ_angle "$opt" "$out"
python -P -m benchmarks.masked_early_out_dx "$opt" "$out"
python -P -m benchmarks.verify_situ_angle "$opt" "$out"
python -P -m benchmarks.report_situ_angle "$out"
```

Omit the output directory on the last command to rebuild the archived tables. [CPU report](../../../../../../benchmarks/report_situ_angle.py) · [Tests](../../../../../../tests/test_situ_angle.py)
