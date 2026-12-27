# QKV precision over 12,000 updates

[Interactive curves](sparse_qkv_long.html) · [Paired measurements](sparse_qkv_long.json) · [2,048-step pilot](sparse_qkv_norm.md)

**Use arm D as the throughput baseline for the 303M sparse encoder.**
Use the [single-run recipe](sparse_recipe.md) with `--qkv vector --warp-norm`.
Arm A remains the BF16 QKV control for matched precision comparisons.
The trainer retains the original defaults so earlier runs can be reproduced.

## Results

**The short-run holdout regression did not persist.** The combined arm
trained 13.0% more tokens per second than the control. It was 0.00050
bits better on the document holdout and 0.00317 bits worse on regular
validation. The paired holdout differences vary by more than the mean
effect. These three seeds support using this combination for throughput
in this workload. They do not establish an equivalence margin.

| Arm | QKV | RMSNorm backward | Validation bits | Native holdout | Common holdout | Native accuracy | k tokens/s | Active s | Wall s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | BF16 | Original | 0.84288 | 0.61275 | 0.61275 | 87.419% | 350.2 | 263.2 | 294.4 |
| B | BF16 | Warp | 0.84372 | 0.61188 | 0.61188 | 87.399% | 362.0 | 254.6 | 288.1 |
| C | MXFP8 | Original | 0.84375 | 0.60928 | 0.60869 | 87.430% | 387.3 | 237.9 | 268.9 |
| D | MXFP8 | Warp | 0.84605 | 0.61225 | 0.61171 | 87.370% | 395.8 | 232.9 | 264.6 |

A and B peaked at 3,918 and 3,917 MiB allocated. C and D both peaked at
4,063 MiB, an increase of 145 MiB from A. C had the lowest mean native
holdout loss. Moving from C to D bought another 2.2% in training throughput.
At fixed weights, evaluating with MXFP8 QKV increased mean holdout loss
by 0.00059 bits for C and 0.00053 for D.

| Native holdout difference from A | 841 | 842 | 843 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| C | −0.00940 | −0.00412 | +0.00312 | −0.00347 | 0.00629 |
| D | −0.00422 | +0.00131 | +0.00141 | −0.00050 | 0.00322 |

At the first finish within each seed (262.6, 258.8 and 269.5 seconds),
estimated mean validation bits were 0.9431, 0.9159, 0.8546 and 0.8480
for A through D. D was about 1,219 updates further along than A. The
two schedules were at different points in cooldown. Use the equal-step
table above to assess the precision trade-off.

## Design

Each of the four recipes trained from scratch for seeds 841, 842 and 843.
The 302,625,040-parameter byte MLM consumed 92.16M tokens per run, in
15 × 512 bidirectional tokens per update. Every arm uses MXFP8 attention,
NVFP4 hybrid top-4 routed SwiGLU forward and MXFP8 routed backward.
QKV is the **input projection**. Attention output storage, router,
output projection and the absence of a shared expert are common to all arms.

The optimizer is the original study's compact AdamW with FP32 masters and
BF16 expert moments. This comparison qualifies that recipe. Production
precision qualification with all FP32 moments would require separate runs.
The peak LR is 0.00035. After step 9,600 the masking rate drops from 30% to
15% and the LR decays. The evaluation mask stays at 15%.

All arms ran in separate processes from one snapshot with Torch
2.15.0+cu132 and CuTe DSL 4.9 on two RTX 5090s. GPU 0 ran 841 A/D/B/C
and 843 D/A. GPU 1 ran 842 C/B/D/A and 843 B/C. A and D always share
a device within a seed. The B and C comparisons to A cross devices on
seed 843. Each process made an independent compilation and timing run.

Initialization, validation fingerprint, training windows, step and token
counts, masked training stream digests, recorded LR and mask schedules
match within each seed. No hybrid range check failed and the allocator
reported zero retries. Validation covered 36,790 masked tokens every 500
steps. The separate holdout covered 420 unseen documents, with 32,351
masked targets distributed across 28 routing pools. We scored updates
3,000, 6,000, 9,000 and 12,000, plus the best validation checkpoint.
The comparison uses the final update regardless of best checkpoint.

**Common BF16 QKV** takes the same checkpoint and re-evaluates it with
only the input projection changed to BF16. All arms keep their own
learned parameters and native expert precision. A and B already use
BF16 QKV. Native minus common is the inference effect for a particular
checkpoint. Common minus A includes training trajectory differences
and any residual numerical variation.

Active training time includes data generation, forward, backward, clipping
and updates. Wall time additionally includes periodic validation, diagnostics
and checkpoint writes. Both exclude compilation, startup and post-training
holdout evaluation. Equal-time results interpolate between validation points
within each seed, stopping at the earliest finish. We estimate intermediate
wall times from the original 3,000-step checkpoint timestamps anchored to
the recorded final wall time. These curves compare the specified fixed-step
schedule. A faster arm reaches LR decay and lighter masking earlier. An
equal-time retraining comparison with retimed schedules could differ.

## Reproduction

Use the [sparse study corpus](sparse_swiglu.md) and an empty local output
directory on a filesystem supporting hard links. Keep about 150 GiB free
for checkpoints. The two training workers use the same environment and
source. The completion script waits for both before launching holdout
evaluation and checks the controls before aggregation.

```bash
export OUT=/path/to/empty/study
export CORPUS="$PWD/training_data/byte150/fineweb.npy"
export PY="$PWD/.venv/bin/python"
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=0 bash benchmarks/sparse_qkv_queue.sh >"$OUT/queue0.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 bash benchmarks/sparse_qkv_queue.sh >"$OUT/queue1.log" 2>&1 &
bash benchmarks/sparse_qkv_finish.sh
```

The completion files are `comparison.json` and `curves.html`. Each arm
retains the per-pool scores, training logs, model and optimizer checkpoints.
Run `python -m benchmarks.sparse_qkv_long "$OUT"` to regenerate the report
from the scored runs. Preserve checkpoint modification times when copying.
