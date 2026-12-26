# Does splitting QKV help Muon under NVFP4?

Follow the [paired direction protocol](../directions/protocol.md) and [head-wise proposal](../directions/muon.md). Keep the NVFP4 SiTU gate, up and down fixed for all four arms. Both attention projections use the stated precision for forward and backward. Attention uses BF16 causal SDPA. Keep RMS prenorm, QK norm, FP32 RoPE and BF16 residuals.

| QKV momentum blocks per layer | MXFP8 projections | NVFP4 projections |
|---|---|---|
| Three 512 × 512 matrices | archived sync_mx | archived pre |
| Twenty-four 64 × 512 matrices | new sync_mx | new pre |

Keep O and gate, up and down whole, with separate gate and up. On the head-wise runs split the same FP32 master and gradient rows as the model's Q, K, V then head layout. Grouping performs independent Frobenius normalizations and five BF16 Newton–Schulz iterations. Use the existing Nesterov momentum 0.95, AdamW RMS matching, peak LR 0.0003, 300 warmup updates, decay, clipping at 1 and AdamW on all remaining parameters. In the MXFP8 backward path reserve the same random draws as NVFP4 for aligned SiTU rounding.

## Outcomes

Compare the late five native validation scores (2,600–3,000), common BF16 scores and paired differences over seeds 713–716. A negative loss difference favors the change. The interaction is the head-wise NVFP4 minus MXFP8 gap less the whole-matrix gap. Inspect both absolute losses, since worsening the MXFP8 reference can also shrink a gap. Use one paired difference per seed. Give means, sample standard deviations and two-sided 95% Student intervals with three degrees of freedom for exploratory estimates. Preserve the original one-sided endpoint tests against the fully MXFP8 model, including MXFP8 SiTU. Report its scores separately. No timing qualification.

At the end of each head-wise run, take the first 4,096 held-out targets and compute a BF16 loss, global clip coefficient and upstream derivatives. For each QKV projection recompute dW in BF16, MXFP8 and NVFP4 with the same inputs and upstream derivatives. Require bitwise agreement between the local and model BF16 gradient. Apply that one common clip coefficient and the same trained momentum to each alternative. For each boundary choice compare the hypothetical Nesterov updates against its own BF16 reference before weight decay and LR. Report relative L2 error, cosine, update RMS and the population coefficient of variation across eight heads within each projection. The gradients, momentum and scale are fixed within each comparison. Head-wise checkpoints alone provide the diagnostic states. This is a sensitivity check conditional on their training history. There is no intervening optimizer step.

Require the original device per seed, training and validation tokens, initialization, initial predictions, final RNG and schedule, with distinct final weights. All 3,000 updates include the optimizer. Code identities for the controls and head worker are checked on replay. Follow the [original environment instructions](../protocol.md) first.

```bash
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_tail_head_muon.py
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_head_muon --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_head_muon --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.report_tail_head_muon
```

## Follow-up control

The first two head runs showed lower loss at both projection precisions. We therefore add four all-MXFP8 runs with the same head optimizer for a like-for-like comparison to the all-NVFP4 runs. This follow-up was chosen before the four-seed result. The all-MXFP8 model has a different stochastic budget because it has no NVFP4 SiTU. Match its random state to the archived all-MXFP8 model and keep the original frozen margins. Also report the paired change in the full precision gap separately from the projection-only gap. This exploratory comparison does not refit the original margins.

In the all-MXFP8 control only, evaluate hypothetical hybrid updates on the same held-out gradients and final momentum as the five-step diagnostic. Use eight ordinary iterations followed by two refinement steps in BF16, without changing training. Check the effective update scale, error and cosine against the BF16-gradient update computed by the same schedule. Test against the measured five-step baseline before making any recommendation about hybrid training.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_head_reference --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_head_reference --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.report_tail_head_muon --with-reference
```

## Input rank check

After seeing elevated errors in the first block, run `python -m benchmarks.tail_head_rank` with the original TinyStories tokens available. This verifies both token hashes, counts unique IDs in the 8 × 512 inputs per update and excludes the final target-only token of each row. The vocabulary includes ID 256. No raw text or gradient tensors are published. The bound concerns the unrounded weight gradient product, before momentum.
