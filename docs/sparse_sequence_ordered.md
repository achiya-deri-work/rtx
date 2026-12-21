# Ordered RMSNorm and six-stage quota repair for the 303M encoder

[Paired samples, traces and learning curves](sparse_sequence_ordered.json) · [Previous profile](sparse_sequence_postsave.md) · [SwiGLU and attention changes](sparse_sequence_followup.md)

The [backward kernel follow-up](sparse_sequence_backward.md) repeats the
4× training run with three schedule changes and the same Muon configuration.

## Training

4× reached **548.14k tokens/s**, a 4.60% steady gain and 0.34% below the
550k target. Including validation and saves, the gain was 3.16%. Peak
allocated memory dropped by 368 MiB. At 2× steady throughput rose 2.40%.
Held-out accuracy improved by 48 targets at each size. Held-out loss
increased slightly at 2× and decreased at 4×. Treat the combined recipe
as an opt-in performance option pending more seeds.

Each pair trained on 92.16M tokens at peak LR 0.00035. The control is the
[checkpoint follow-up](sparse_sequence_seeds.md#checkpoint-follow-up).
2× used seed 841 on GPU 0 for 6,000 updates. 4× used seed 842 on GPU 1 for
3,000 updates. Both cards are RTX 5090s. Each comparison uses the same
initial parameters, stream hashes, learning-rate schedule, Muon winners
and evaluation targets. The 32,351 held-out targets in 420 sequences use
the same unfused evaluation path for all models.

| Run | Steady kTok/s | Training kTok/s | Wall kTok/s | Peak allocated GiB | Validation loss / accuracy | Held-out loss / accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 2× Control | 424.86 | 424.49 | 403.49 | 5.310 | 0.55418 / 83.544% | 0.39705 / 88.081% |
| 2× Combined | 435.08 | 435.35 | 412.84 | 5.128 | 0.55056 / 83.604% | 0.39914 / 88.229% |
| 4× Control | 524.01 | 523.77 | 503.77 | 5.619 | 0.56153 / 83.474% | 0.40719 / 87.886% |
| 4× Combined | 548.14 | 548.15 | 519.71 | 5.260 | 0.55948 / 83.338% | 0.40283 / 88.034% |

Steady is the median of 50-update intervals after startup, excluding
the interval immediately following each save. Training averages the full
training budget. Wall time includes validation and checkpointing.
Each batch size has one paired seed. Small score changes need replication.

## GPU replay

The control uses the saved BF16 product, separate QKV gradient packing,
backward schedule 31, separate residual norm and ten quota stages. The
candidate recomputes the product, fuses inverse packing, uses schedule 32,
fuses seven residual boundaries and uses six quota stages. The paired
comparisons used GPU 1 for 2× and GPU 0 for 4×. Each sample restores the
final control weights, resets optimizer and scale state and runs six
updates at LR 0.000035. The four blocks were ABBABAAB, BAABABBA,
BAABABBA and ABBABAAB with four-second gaps.

| Sequence | Median ms/update, control → combined | Paired speedup |
|---|---:|---:|
| 2× | 33.936 → 32.963 | 1.0292× |
| 4× | 59.121 → 56.402 | 1.0481× |

All twelve reset checks matched assignments, rounds, loss and hits. The
maximum relative change in gradient norm was below 0.009%. Repeated control
updates also differ slightly because FP32 atomic accumulation order varies.

## What changed

- P3 follows the compiled Torch 2.15 D768 reduction. Each warp handles a row
  as three eight-channel vectors per lane. It reduces even and odd channels
  separately and then uses descending butterfly distances. The isolated
  30,720-row check matched residuals, inverse RMS and normalized values
  exactly. Adding this fusion alone to the newer attention and product
  path improved 4× update time by 1.46%. Other compiler versions and shapes
  may use different trees. The original fusion stays available.
- P4 bins the source proposals directly and routes accepted source keys
  into target bins in the same pass. Stable keys include the proposal index.
  Each bin has 2,048 entries. If a bin overflows and requires selection,
  its CTA reconstructs all its keys in a shared overflow region sized
  for the total proposal count. The two passes reuse that space. Extra
  key storage per workspace is 1.875 MiB at 2× and 3.75 MiB at 4×.
  Exact comparisons covered 44 and 50 captured rounds respectively,
  plus forced overflows, ties and changing inputs on graph replay.

## Fresh Nsight Systems profile

Mean GPU ms over ten CUDA graph updates. Muon streams are overlap-adjusted.
These are timing traces. The earlier hardware counters were not repeated.

| Region | 2× | 4× |
|---|---:|---:|
| Forward | 7.41 | 15.63 |
| Backward | 14.67 | 30.06 |
| Model graph overhead | 0.64 | 0.74 |
| Optimizer update including gaps | 10.52 | 10.94 |
| **Total** | **33.25** | **57.36** |

The eight combine and norm boundaries took 0.70 / 1.72 ms. The quota
kernels took 0.53 / 0.78 ms across 251 / 292 mean launches. At 4× the
largest remaining model kernels are attention backward (3.48 ms),
expert dY and X preparation (2.76 ms) and inverse RoPE with QKV packing
(2.11 ms). Their times are included in the phase totals.

## Reproduction

Use revision `3ac3756` to reproduce the timings above. Use the 2× or 4× Sequence recipe with
`--inverse-pack --swiglu-pack recompute --ordered-combine-norm`.
The quota path is selected automatically for the measured 120- and
240-segment, top-4, 512-slot schedules with the 256-thread cached selector.
Use the same flags with `benchmarks.profile_sparse_sequence` to replay an
older checkpoint. Run from the repository root with one visible GPU and
the original Muon tuning cache.

For example, repeat the 4× run with a fresh output directory and archive
on the same filesystem tiers as the control.

```bash
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_sparse_mlm "$RUN" swiglu \
  --corpus "$CORPUS" --attention mxfp8 --qkv vector --warp-norm \
  --execution wide --outer-scales hybrid --seed 842 --lr .00035 \
  --keep-eval-checkpoints --async-checkpoint --checkpoint-archive "$ARCHIVE" \
  --archive-max-pending 24 --expert-optimizer full_split --windows-per-update 4 \
  --steps 3000 --log-every 50 --save-every 500 --eval-every 500 --val-batches 32 \
  --sequence-transport --ordered-combine-norm --inverse-pack --swiglu-pack recompute
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_sparse_sequence \
  "$RUN" "$RUN/eval.json" --corpus "$CORPUS"
```

For 2× use GPU 0, seed 841, two windows and 6,000 steps. The measured
runs serialized the two background SSD writers with a file lock.
