# Faster 303M sparse encoder training

The default 2× and 4× Sequence recipe now uses three changes in backward.
They improved paired training-step throughput by **3.7% at 2×** and
**6.3% at 4×**. Adding the experimental forward fusion raised those gains
to **4.6% and 7.7%**. All four timing blocks favored each change at both sizes.

[Interactive before and after profiles](sparse_sequence_profile/index.html) · [Original GPU profile](sparse_sequence_profile.md) · [Timing samples, operation totals and training curves](sparse_sequence_optimizations.json)

## Paired measurements on RTX 5090

2× runs 30 sequences of 512 tokens. 4× runs 60. Each uses per-sequence
Sinkhorn with exact top-4 assignment in groups of 15 sequences. The model
has eight layers of width 768, 60 routed H256 SwiGLU experts, NVFP4 forward,
MXFP8 backward and bidirectional MXFP8 MHA with 12 heads of width 64.
The optimizer uses five-step full expert Muon and AdamW elsewhere.

| Comparison | 2× ms/update | Speedup | 4× ms/update | Speedup |
|---|---:|---:|---:|---:|
| Original → P0–P2 | 35.289 → 34.010 | 1.037× | 62.618 → 58.902 | 1.063× |
| P0–P2 → add P3 | 34.024 → 33.749 | 1.009× | 58.926 → 58.281 | 1.011× |
| Original → P0–P3 | 35.374 → 33.783 | 1.046× | 62.683 → 58.143 | 1.077× |

The two arms of each comparison ran on the same GPU with Torch 2.15.0+cu132.
Each sample started from the same seed 843 final weights and reset optimizer
and scaling state. It ran six consecutive updates at LR 0.000035 with the
original masks, input transfers from staged GPU tensors, conditional repair
graphs and full optimizer. The setup, compilation, state resets, disk I/O
and validation were outside the CUDA events. Each group ran four samples
per arm in the order ABBABAAB, BAABABBA, BAABABBA, ABBABAAB, with four
seconds between groups. Times are pooled medians per update. Speedups
use the reciprocal of the median within-group latency ratio.

## Where the time went

These are means over ten Nsight Systems updates on the original seed 843
checkpoints, summed across all eight layers. The traces include the final
unfused layer. Their LR was zero to keep the weights fixed. Clocks and
routing work can vary across captures. Use the paired results above for
whole-step speedups. The isolated 2× core timings were order-sensitive.
P3 alone falls inside the 2% whole-step timing tolerance even though the
direction was consistent across all four groups.

| Operation | 2× before → after, ms | 4× before → after, ms |
|---|---:|---:|
| P0 expert route gradient and packing | 2.686 → 1.956 | 6.289 → 4.169 |
| P1 attention backward core | 1.970 → 1.795 | 3.829 → 3.652 |
| P2 output projection dW including restore and cast | 1.467 → 0.802 | 2.991 → 1.632 |
| P3 expert combine, residual and next RMSNorm | 0.898 → 0.687 | 2.512 → 1.690 |

**P0.** Compute the route gradient using the actual saved expert output.
Validate each slot once and reuse its token index for all 24 feature tiles.
Visit 128 slots across experts and pack four adjacent 32-column tiles at
a time to improve reuse of X and dY. All four expert gradients matched
bit for bit in the isolated comparisons. Full layer backward improved
1.067× and 1.170×. The 2,176-slot padded case used by randomized groups
improved 1.163× in isolation. No randomized training speedup is inferred.

**P1.** The CuTe backward grid advances heads before K tiles, spreading
concurrent dQ atomic updates across heads. The tuner retains the old
schedule. This becomes the opening choice for noncausal 12-head MHA64
with a 512-token bound and 30 or 60 sequences. The isolated core gained
about 6%. dK and dV were identical and the FP32 dQ relative L2 difference
was below 3e-8.

**P2.** Restore the packed attention output once for dW and the softmax
gradient. The vendor GEMM writes FP32 before one BF16 cast. The dense O
temporary costs 22.5 or 45 MiB and FP32 dW costs 2.25 MiB. No extra copy
survives from forward. The ordinary BF16 GEMM with reduced-precision
reduction produced 0.235% relative dW error against the FP32 reference.
The selected path and original kernel were both within 0.166%. The new
path ran 1.60× and 1.65× faster in isolation. Existing public attention
plans retain their prior scratch policy.

**P3.** A CuTe kernel combines four expert slots, adds the skip in FP32,
rounds to BF16, normalizes and writes both outputs and the inverse RMS.
Seven inter-block boundaries avoid a separate FP32 branch. The existing
adjoint returns FP32 gradients to experts and BF16 gradients to the skip.
At 2× the isolated boundary went from 135.9 to 89.9 µs and at 4× from
327.2 to 210.0 µs. The reference is the compiled training graph with
autograd enabled.
Eager execution can round the branch before adding the skip. Relative
L2 error of the isolated normalized output was below 0.001%.

Six separately reset, trained-weight checks per size gave identical hard
assignments, loss, hits and repair counts for P0–P2. Their optimizer
differences were comparable to repeating the control. P3 matched the
isolated residual exactly, but changing the FP32 norm reduction order
affected discrete routing downstream. The largest fraction of top-4
entries replaced in any layer was 6.20% at 2× and 5.30% at 4×. The largest
absolute batch loss changes were 0.00316 and 0.00083. P3 stays opt-in.

## Matched training

The [three-seed follow-up](sparse_sequence_seeds.md) reports all 18 runs,
including the 2× default and the incremental effect of P3.

The seed 843 runs used 92.16M tokens each, 6,000 or 3,000 updates, the
same initial weights, LR schedule for each batch size, offset and mask
stream, validation set, and 32,351 unseen targets across 420 sequences.
All checkpoint evaluations used the same unfused inference path.
One seed per recipe cannot establish equivalence.

| Recipe | Steady kTok/s | Training kTok/s | With saves and validation kTok/s | Validation loss / accuracy | Unseen loss / accuracy |
|---|---:|---:|---:|---:|---:|
| 2× original | 406.5 | 397.5 | 382.6 | 0.54620 / 83.94% | 0.39655 / 88.31% |
| 2× P0–P3 | 445.4 | 404.2 | 386.1 | 0.54877 / 83.90% | 0.39740 / 88.15% |
| 4× original | 476.0 | 469.2 | 455.9 | 0.56422 / 83.37% | 0.41067 / 87.85% |
| 4× P0–P2 | 506.9 | 487.6 | 472.6 | 0.55686 / 83.50% | 0.41055 / 87.79% |
| 4× P0–P3 | 513.5 | 469.1 | 449.9 | 0.56528 / 83.25% | 0.41159 / 87.74% |

The default 4× run used the original GPU and queue limit, with no other
training job writing checkpoints. Its longest checkpoint write took
3.18 seconds. Relative to the original run, the steady rate changed by
+6.5% and throughput including saves and validation by
+3.7%.

Steady rates use median 50-step windows excluding startup and the first
interval after each save. The P0–P3 runs shared SSD staging and HDD
archival while training concurrently. Their longest checkpoint writes
took 7.18 and 8.08 seconds, up from 1.65 and 1.72. The 2× run also
changed 5090 cards and used a queue limit of 16 instead of 24. These
historical wall-time comparisons include those differences. Both sizes
stayed at 5.31 and 5.62 GiB peak allocated during training, respectively.
Capture startup peaked separately at roughly 6.41 and 9.79 GiB.

## Reproduce

Use the existing corpus and training environment. Supply fresh output and
archive directories. For 2× use two windows and 6,000 steps. Add
`--combine-norm` for P3.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_sparse_mlm "$RUN" swiglu \
  --corpus training_data/byte150/fineweb.npy --attention mxfp8 --qkv vector \
  --warp-norm --execution wide --outer-scales hybrid --expert-optimizer full_split \
  --sequence-transport --seed 843 --lr 0.00035 --windows-per-update 4 --steps 3000 \
  --log-every 50 --save-every 500 --eval-every 500 --val-batches 32 \
  --keep-eval-checkpoints --async-checkpoint --checkpoint-archive "$ARCHIVE" \
  --archive-max-pending 16
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_sparse_sequence "$RUN" "$RUN.json"
```

For a fresh timeline on a fixed checkpoint, use the command below. Omit
`--combine-norm` to follow the checkpoint setting or use
`--no-combine-norm` to disable fusion.

```bash
mkdir -p "$TRACE"
CUDA_VISIBLE_DEVICES=0 nsys profile --sample=none --cpuctxsw=none --trace=cuda \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  --export=sqlite -o "$TRACE/step" python -m benchmarks.profile_sparse_sequence \
  "$RUN/swiglu" training_data/byte150/fineweb.npy "$TRACE" trace --combine-norm
python -m benchmarks.sparse_sequence_report "$REPORT" "$TRACE"
```
