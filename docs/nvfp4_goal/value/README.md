# What changes Muon learning in the V projection?

The [QKV slice study](../qkv_source/README.md) found V had the largest average effect among Q, K and V. This follow-up isolates both operands of V inside the same logical QKV layer. It also tests whether simply matching the length of each operand vector is sufficient.

## Decision after six fresh seeds

**Keep the native V projection.** Input gain was the only magnitude correction to improve all four means in the first screen. It did not reproduce at 600 steps on seeds 714–719.

| Held-out metric | Control | Input gain | Paired change | SD of changes | Improved seeds |
|---|---:|---:|---:|---:|---:|
| Native loss | 0.939837 | 0.939742 | −0.000095 | 0.002831 | 3/6 |
| Native accuracy % | 71.3243 | 71.3187 | −0.0056 pp | 0.1502 pp | 4/6 |
| Common loss | 0.934521 | 0.934702 | +0.000182 | 0.003121 | 3/6 |
| Common accuracy % | 71.4845 | 71.4448 | −0.0397 pp | 0.0950 pp | 1/6 |

The [confirmation](confirm.csv) used seeds 714–716 on GPU 0 and 717–719 on GPU 1. Each seed's control and trial shared a device. Native loss improved on all three GPU 0 pairs and worsened on all three GPU 1 pairs. The seed sets differ between boards, so these measurements cannot attribute the split to hardware. At step 100 common loss was 0.00518 higher on average. At step 400 it was 0.00120 lower. Choosing an earlier checkpoint could reverse the conclusion.

All 36 runs completed, totaling 21,600 optimizer steps. The [compiled tests](../../../tests/test_eden_value_probe.py) verified unchanged Q and K, exact dX and dW for fixed incoming gradients, matched RNG state and the BF16 evaluation path. We did not find a repeatable benefit from this specific correction in this short screen. The experiment does not distinguish direction error from optimizer sensitivity or slower learning dynamics.

## Three-seed screen

The first two columns use each training recipe at evaluation. The last two put every run on the same BF16 evaluation path. Loss is in nats per held-out byte. Accuracy is the percentage of targets predicted correctly.

| Study and V change | Native loss | Accuracy % | Common loss | Common accuracy % |
|---|---:|---:|---:|---:|
| Restore control | 0.93866 | 71.352 | 0.93291 | 71.514 |
| Restore X | 0.93870 | 71.322 | 0.93371 | 71.487 |
| Restore W | 0.93871 | 71.408 | 0.93312 | 71.547 |
| Restore both | 0.93592 | 71.407 | 0.93060 | 71.597 |
| Gain control | 0.94009 | 71.311 | 0.93599 | 71.494 |
| X gain | 0.93899 | 71.332 | 0.93393 | 71.542 |
| W gain | 0.94148 | 71.239 | 0.93555 | 71.418 |
| Both gains | 0.93844 | 71.312 | 0.93395 | 71.445 |

**Restoring either operand alone left mean native loss flat.** Restoring both changed loss by +0.00277, −0.00563 and −0.00534 across seeds 711–713. The mean improvement of 0.00274 is sensitive to the seed. The two-factor interaction is −0.00283, so treating the average marginal contributions as independent sources of error would misrepresent the observation.

**Only input gain improved all four means.** The common loss changes were −0.00167, +0.00127 and −0.00577. The common accuracy gain comes mostly from seed 713. Adding weight gain reduced common accuracy by 0.049 percentage points versus control. We chose the input-only intervention for confirmation.

[Restore trajectory](restore_trajectory.csv) · [Restore effects](restore_effects.csv) · [Gain trajectory](gain_trajectory.csv) · [Gain effects](gain_effects.csv)

Each effects file averages both switch orders per seed. The interaction is the joint change minus the sum of the two single-operand changes from control.

## Design

Each initial study has four arms, three seeds (711–713), 600 updates and 8192 tokens per update. Each run trains on 4,915,200 TinyStories byte targets. We evaluate on the same 131,072 held-out targets every 100 updates. The 32,067,840 parameter causal decoder has six layers, D768, twelve 64-dimensional heads, H1280 SiTU, RMS prenorm, RoPE, QK norm and no sink. The projections and SiTU use the experimental NVFP4 recipe. Muon updates the logical hidden matrices separately with Nesterov and five Newton–Schulz iterations. AdamW owns the other parameters.

Both studies compute the unmodified QKV result. Q and K pass through unchanged. The [intervention](../../../benchmarks/eden_value_probe.py) changes only the forward V slice and sends its incoming gradient through the original NVFP4 backward rule. The outgoing gradients can differ during learning because the forward pass changes the loss. Common evaluation switches the trained projections and MLPs to BF16. Native evaluation uses the training intervention.

* **Restore**, GPU 0. Decode V operands from their actual E2M1 payloads and E4M3 scales. Use a BF16 GEMM in all four arms. Replace neither, the projection input X, the V weight W or both with the original BF16 tensor. Q and K keep the actual NVFP4 GEMM.
* **Gain**, GPU 1. Keep the NVFP4 GEMM. Multiply each V output by the ratio of original to decoded L2 norm of the token's input row, its output channel's weight row, both or neither. A zero decoded vector gets unit gain. Compute the correction in FP32 and round the result to BF16.

Compare each arm to its own control. The BF16 GEMM on decoded operands and the hardware NVFP4 GEMM have different accumulation paths. The extra work serves numerical attribution. Timings and allocations in the raw logs include that work and are excluded from the speed scorecard. Three seeds and one short training budget give limited resolution.

## Reproduction

These records predate the independent projection stores. In a scratch copy, apply [the matching source patch](../projection_stores/before_stores.patch) with `git apply docs/nvfp4_goal/projection_stores/before_stores.patch` before auditing or reproducing these records. Leave the older matrix patch unapplied.

Use a fresh directory and the experimental checkout with the two-bank overlap implementation. Keep the layout trial patch unapplied. The [report](../../../benchmarks/report_eden_value.py) verifies the recipe and intervention fingerprints, optimizer policy, seed initialization, data hashes, common initial readout, finite gradients and complete validation trajectory before computing paired effects.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.eden_value_probe "$out" restore
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.eden_value_probe "$out" gain
python -m benchmarks.report_eden_value "$out"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.confirm_eden_value "$out" --cohort 0
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.confirm_eden_value "$out" --cohort 1
python -m benchmarks.confirm_eden_value "$out"
python -m pytest -q tests/test_eden_value_probe.py tests/test_eden_qkv_source.py
```
