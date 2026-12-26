# Does the hybrid Muon polynomial improve learning in blocks 2–16?

Use the [head-wise experiment](../head_muon/protocol.md) and its archived runs for all-MXFP8 and all-NVFP4 linear layers. Each precision covers the projections and SiTU in both passes. The attention core remains BF16. Freeze the 16-block D512 model, FP32 RoPE, RMS prenorm, QK norm, Nesterov, clipping, data, initialization, device per seed and stochastic stream per precision. The matrix boundaries are the same for all runs.

For QKV in blocks 2–16, branch off the ordinary fifth Newton–Schulz iterate. Apply three more ordinary quintic iterations followed by two refinement iterations with coefficients 2, −1.5, 0.5. Keep the first block and O, gate, up and down on the five-step schedule throughout. The first-block exception is motivated by the [local diagnostic](../head_muon/README.md). The 8+2 calculation stays in BF16. Preallocate zero momentum to apply the intervention from the first update. Test unchanged weights against the original first-step implementation.

| Recipe | QKV update in blocks 2–16 |
|---|---|
| Five | Archived five-step direction |
| Raw | Direct 8+2 direction |
| Matched | 8+2 scaled to the L2 norm of the fifth iterate of each head on that step, then rounded to BF16 |

Record the achieved RMS after AdamW matching and before LR and weight decay. Check that the matched variant changes each head's RMS by less than 0.5% and its mean absolute relative change is below 0.05%. Record cosine to the fifth iterate of the current momentum and count all 3,000 updates, including graph replay. Each matched trajectory uses its own state at each step. It does not borrow momentum from the separate five-step trajectory. Comparing raw to matched estimates how much the rescaling policy matters over training.

Compare the mean native held-out loss at steps 2,600 through 3,000 and report common BF16 validation, accuracy, clipping, and frozen endpoint checks. Compare paired differences by seed and the change in the all-NVFP4 minus all-MXFP8 gap. Use two-sided 95% Student intervals across four paired seeds for exploratory differences. Keep the original endpoint margins for paired one-sided checks against the matching MXFP8 recipe. Do not claim a speedup. The additional reductions for the RMS control and diagnostics are experimental.

Run the [head-wise controls](../head_muon/protocol.md) first, including the all-MXFP8 reference. Alternate raw and matched order by seed and board. Train NVFP4 first and then MXFP8.

```bash
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_tail_head_hybrid.py
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_head_hybrid --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_head_hybrid --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.report_tail_head_hybrid
```

## Cost at fixed weights

Apply the same numerical policies without the audit reductions. Include a third timing-only policy applying 8+2 to every Muon matrix, retaining per-head QKV. [DeepSeek V4, §2.4 and Algorithm 1](https://arxiv.org/pdf/2606.19348#page=14) applies its hybrid schedule across Muon-managed weights. This timing case changes the scope of our polynomial without reproducing their architecture or optimizer.

On each HOME GPU, check the archived five-step NVFP4 trajectory at steps 400 and 500. Restore the same step-400 model, optimizer, tokens and random state before each six-update timed sequence. Each pair has four interleaved groups of eight samples with four-second gaps and reversed labels and policy order on the second GPU. Use full-update CUDA events, separate phase events and a 2% screen. Compare 18 consecutive phase-instrumented updates against ordinary replay for loss, accuracy, gradient norms, parameter and optimizer state and RNG. Only the last 16 enter the phase medians. The helper and observed GPU telemetry are recorded with each pair.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_tail_head_hybrid --seed 713 --modes all raw matched &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.profile_tail_head_hybrid --seed 714 --modes matched raw all &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.report_tail_head_cost
```
