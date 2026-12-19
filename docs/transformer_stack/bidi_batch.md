# MXFP8 attention error versus effective batch size

19 December 2026 · two HOME RTX 5090s · Torch 2.14.1+cu132

[Per-group measurements](bidi_batch.json.gz) · [Replay script](../../benchmarks/study_bidi_batch.py)

**With 32× more tokens, the absolute gradient discrepancy shrank 5.53×
and the relative AdamW step error shrank 4.50×.** Relative gradient error
changed much less because the BF16 gradient norm also shrank.

These are two 40.26M bidirectional byte-MLM checkpoints trained with plain
MXFP8 attention (seeds 923 and 927, step 16,384). We compared the full
parameter vectors at identical weights. For each seed we reused 128 held-out
packs of 16,384 tokens from the [gain study](bidi_gain.md), with 802 packed
segments and 315,416 masked targets. The earlier 16-pack one-step study used
a separate set of diagnostic windows.

The table gives means of per-seed medians of relative L2 error against BF16
and the mean of per-seed RMS absolute L2 gradient discrepancies. Each size
partitions the same 128 packs into non-overlapping groups. Each group forms
one effective batch. The largest size has only four groups per seed.

| Tokens/update | Groups/seed | Plain absolute gradient discrepancy | Plain gradient error | Plain AdamW error | K gain AdamW error |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 128 | 0.05624 | 12.25% | 6.85% | 4.81% |
| 32,768 | 64 | 0.03983 | 12.19% | 5.30% | 3.74% |
| 65,536 | 32 | 0.02821 | 12.21% | 3.96% | 2.78% |
| 131,072 | 16 | 0.02004 | 11.97% | 2.90% | 2.06% |
| 262,144 | 8 | 0.01423 | 11.63% | 2.10% | 1.49% |
| 524,288 | 4 | 0.01017 | 11.12% | 1.52% | 1.07% |

Each microbatch uses ordinary BF16 attention, plain MXFP8 panels or K-only
gain correction with identical data and masks. We combine FP32 gradients
weighted by masked targets, then clip once to global norm 1 and take one
fused AdamW step. The replay restores FP32 parameters, moments, counters,
weight decay and learning rate before each comparison. This models gradient
accumulation at a fixed optimizer state. It gives no estimate of retraining
with a different batch schedule or of reduced forward error on a single token.

For plain MXFP8, RMS gradient discrepancy at 32× was 18.1% of the original,
close to the 17.7% predicted for independent zero-mean noise. BF16's own
RMS gradient norm fell from 0.459 to 0.098, whereas its RMS parameter step
norm changed only from 0.0564 to 0.0508. The RMS update discrepancy stayed
at 13.4–14.1% of the sample RMS spread of BF16 steps around their group mean.
This is a ratio of norms and does not imply independent or additive variance.

Run once per original checkpoint using a distinct output path.

```bash
python -m benchmarks.study_bidi_batch "$MX40" "$CORPUS" batch.json --gain
```
