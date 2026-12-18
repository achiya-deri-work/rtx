# Packed MXFP8 attention training on a 151M encoder

Both models learned the masked-byte task. On 1,258,043 held-out targets,
the combined projection and long backward schedule together increased
loss by **0.00182 bits per masked byte**. Accuracy fell by 0.0104 percentage
points. This comparison used one seed and cannot establish equivalence
or attribute the gap to either change individually.

| Training schedule | Validation bits | Holdout bits | Holdout accuracy | Updates clipped |
|---|---:|---:|---:|---:|
| Separate QKV, default backward | 0.276814 | 0.301164 | 93.686% | 5.04% |
| Combined QKV, local dK/dV | 0.276906 | 0.302984 | 93.675% | 5.18% |

Both arms used MXFP8 attention. The common scorer used separate BF16 QKV
projections and the default MXFP8 attention schedule for both checkpoints.
Native scoring gave the same results. Resampling 32 paired blocks of 16
consecutive windows 10,000 times gave a 95% interval of +0.00068 to
+0.00302 bits. It measures variation over the held-out text conditional
on these two models. The 512 holdout windows and the 32 routine validation
windows were reserved before training and separated by a document boundary.

[Curves, held-out window scores, stream hashes and paired intervals](convergence.json.gz)
cover all 28 post-initialization validation points. Initialization, corpus,
validation and training-stream hashes matched. The evaluator reloaded
both checkpoints and verified finite FP32 parameters and AdamW moments
at update 28,672. No nonfinite updates occurred. The two RTX 5090s took
60.8 and 56.9 minutes respectively. Different devices ran the two arms.
Use the [interleaved comparisons](attention.md) for timing.

## Recipe

- FineWeb-Edu byte corpus from the [earlier encoder study](../byte_attention/fineweb/README.md).
  Each model saw 469,762,048 positions, 16,384 per update, with 126,821,677
  prediction targets. Packed attention restarts at document and window
  boundaries and every 4,096 positions. Both runs used seed 841.
- 151,299,472 parameters, 18 pre-LayerNorm blocks, width 1,024, eight
  bidirectional 64-wide heads, Q/K RMSNorm, split-half RoPE, learned
  query gains, tied embeddings and a 2,048-wide MXFP8 gated GELU MLP.
  The training mask rate drops from 30% to 15% during cooldown.
  Evaluation hides every selected byte at a fixed 15% rate.
- AdamW with FP32 parameters and moments, peak learning rate 0.0003,
  1,792 warmup updates, cosine decay over the final fifth and global norm
  clipping at 1. Both arms use FP32 dQ accumulation and BF16 projections.
- Torch 2.14.1+cu132. CUDA graphs replayed forward and backward.
  The run predates [direct dV and checkpointing](direct_qkv.md).
  Neither was tested for convergence here.

## Reproduce

To recover the earlier attention implementation, apply the
[training schedule patch](training_schedule.patch.gz) in a disposable
checkout of this revision. The current implementation can also run the
same recipe by skipping the patch. Use a fresh output directory and the
prepared FineWeb-Edu token file.

```bash
gzip -dc docs/transformer_stack/training_schedule.patch.gz | git apply -
corpus=training_data/byte150/fineweb.npy
run=research_data/encoder151-replication
for arm in reference both; do
  python -m benchmarks.train_attention_convergence --arm "$arm" --steps 28672 \
    --corpus "$corpus" --output "$run" || exit 1
  python -m benchmarks.report_attention_convergence "$run" --score-arm "$arm" \
    --corpus "$corpus" || exit 1
done
python -m benchmarks.report_attention_convergence "$run"
```

The [trainer](../../benchmarks/train_attention_convergence.py) also accepts
`--arm combined` or `--arm local` to isolate the two changes. Pass the same
name as `--candidate` to the [reporter](../../benchmarks/report_attention_convergence.py).
