# Projection dY transfer protocol

Use the [E32 projection comparison](../masked_e32/projections/README.md) as the initial result. Evaluate the same policy on E128 and both previously qualified dense encoders. The models reuse seeds and examples. The three further architectures test transfer within the TinyStories masked-byte task. They do not supply an independent corpus or nine independent seeds.

## Models and arithmetic

| Model | Width | Blocks | FFN | Sequences × 512 | Additional validation targets |
|---|---:|---:|---|---:|---:|
| E32 | 512 | 6 | H512 shared and top four of 32 H128 | 16 | 157,696 |
| E128 | 768 | 4 | H512 shared and top four of 128 H128 | 64 | 630,784 |
| D512 | 512 | 6 | Dense H1280 | 16 | 157,696 |
| D1024 | 1,024 | 8 | Dense H2560 | 16 | 157,696 |

Retain bidirectional BF16 attention, 64-wide heads, QK RMSNorm, RMS prenorm, FP32 rotary tables and no sink. MoE uses Sinkhorn per sample with QB and repair across the entire batch. E128 uses optimizer-prepared expert weights with checked delayed scales. E32 uses published maxima and prepares weights in the forward path. Keep the original training schedules and optimizer settings within each model. See the [E128](../masked_e128/protocol.md), [E32](../masked_e32/projections/protocol.md) and [dense](../masked_dense/joint_rotation/protocol.md) protocols.

MXFP8 and NVFP4 cover QKV, O and SiTU forward and backward. Compare two variants with identical NVFP4 forward. In the two-choice arm, change only the incoming gradient G of the QKV and O linears. Both orientations of G are packed independently in groups of 16. The X and W packers and all expert and dense SiTU packers are unchanged.

For a nonzero group g, let u = g / max |g|. Round 6u and 4u independently to E2M1. Select the candidate q maximizing (u·q)² / (q·q), breaking ties in favor of 6. The selected payload uses the same MS-EDEN correction ‖g‖² / (g·q) as the original algorithm. Zero groups get zero corrected scale. The existing BF16 scale staging, FP32 reductions, stochastic E4M3 scale rounding, GEMMs and optimizer are unchanged. This criterion compares the direction before scale rounding. It gives no guarantee on a matrix product or the resulting trajectory.

The [E128 implementation](../../../benchmarks/train_e128_projection_dy.py) applies the selection inside the fused inverse rotary and QK RMSNorm backward kernel, including V, and in the separate O packer. The [dense implementation](../../../benchmarks/train_dense_projection_dy.py) applies it to both ordinary projection packers. All overrides are scoped to benchmark graph capture. The [GPU test](../../../tests/test_e128_projection_dy.py) uses a quarter rotation and zero-mean inverse gradients to check both layouts against an independent E2M1 grid, including zero groups, scale maxima and the unchanged normalization derivative.

The test covers one, two and four tiles. A fully zero head must give zero payload values and scales. When only half a head is zero, the other half can leave an FP32 RMSNorm correction even when its dot product cancels mathematically. We measured up to 3.26 × 10⁻⁸ in the unfused path. For those groups the test bounds both the decoded residual and the unfused reference error by 2⁻²⁴. It checks the selected payload, direction score and corrected scale on nonzero groups in both orientations.

## Pairing, scoring and timing

Use seeds 741–743 with AdamW on HOME GPU 0 and Muon plus AdamW on GPU 1. Both devices are RTX 5090s. Train 1,500 updates, masking exactly 77 positions per sequence. Each precision pair uses the same initialization, masks, schedules and sequence order. Verify each control against its original 1,500 loss, accuracy and pre-clip norm records. Check original-window validation at 12, 384, 756, 1,128 and 1,500. Verify equal scores before the first backward, different first gradient norms and equal continuing RNG between the two NVFP4 arms. Reject nonfinite state or range repairs.

The primary score is the loss in nats per hidden byte after training on the additional 128 validation batches. These precede the original 16 validation batches and use corruption seed 19874. The larger E128 window overlaps some of the other models' validation bytes. Compare the arms within each model. The common evaluator reads all final learned weights in the MXFP8 model, including rounded E128 routed masters. Restore the original control and repeat the readout. This evaluation can also change expert assignments. The secondary score averages the final two original-window checks. Negative loss changes favor the candidate. Show individual seeds, paired sample standard deviations and the range of means obtained by dropping one seed at a time. Use this range only to assess sensitivity to a single seed. No equivalence margin was chosen for these exploratory comparisons.

All three arms use fullgraph compiled training with CUDA graph replay. After 12 startup updates, time 16 intervals of 93 consecutive updates per arm. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps between groups and a reversal by seed and board. The prior E32 run interleaves five additional policies, with the same pairwise order. Training time includes the optimizer, weight publication where applicable, metric readback and range checks. Validation, compilation and gaps are outside timing. Compute control median divided by trial median within each group. Report the reciprocal median of inverse ratios over 12 groups. Phase timings are CUDA events from the last step in each interval. Memory is incremental allocated memory during setup alongside other resident graphs. E32 reuses the same graphs after the first seed, so only its first setup enters the memory comparison.

For E128, the training-clock comparison uses the first MXFP8 interval boundary reaching or exceeding the NVFP4 training time. Interval times are from the new run. Original-window MXFP8 scores at intermediate boundaries come from the [archived identical MXFP8 trajectory](../masked_e128/README.md). The new controls must match every training record and all five shared checks. Report the step and extra seconds granted to MXFP8. This comparison changes data consumption.

## Reproduction

Use the [original HOME environment](../masked_e32/gradients/protocol.md#reproduce) and TinyStories byte shard. Keep the original E32 data in place. Set `out` to a fresh directory shared between the two workers. Run the following once for each pair of board and optimizer, with 0 for adamw and 1 for muon. Use one process per idle board.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="$board" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.train_e128_projection_dy "$opt" "$out"
python -P -m benchmarks.train_dense_projection_dy "$opt" "$out"
```

After both workers finish, rebuild the tables and offline comparison. The corpus option rechecks the held-out hashes and regenerates the training masks for both batch sizes.

```bash
python -P -m benchmarks.report_projection_dy --root "$out" \
    --corpus training_data/tinystories-train-00000.byte_tokens.npy
python -P -m pytest -q tests/test_projection_dy_archive.py tests/test_e128_projection_dy.py \
    tests/test_e32_projection_fit.py tests/test_situ_angle.py
```
