# Does subtracting the mean key help packed MXFP8 attention?

19 December 2026 · two HOME RTX 5090s · PyTorch 2.14.1+cu132 · working tree based on `9ecfce2`

[Window scores, optimizer errors and layer measurements](bidi_center.json.gz) · [Earlier precision study](bidi_numerics.md)

**Keep the existing MXFP8 path.** Subtracting the mean reduced local rounding
error slightly. The apparent 151M loss improvement on the first 128 windows
reversed on the remaining 384. Fixed and EMA centers gave inconsistent
results. This is evidence for packed byte encoders with MXFP8 attention.
NVFP4 and image encoders remain untested here.

## What changed

For each packed sequence and KV head, compute the FP32 mean of the post-RoPE
BF16 keys across tokens. Subtract that vector in FP32 inside the existing
32 × 32 square quantization scheme, before computing the block scale. The
benchmark uses E4M3 values and E8M0 scale codes. Q, V, the attention kernel,
the projection weights and the MLP stay fixed within each comparison.

For each query, this shifts all visible scores by the same scalar. Ordinary
softmax cancels that shift in exact arithmetic. The experiment uses no sink
or score soft cap. We also tested a fixed mean and a frozen exponential
moving average (EMA) per layer, head and channel. We estimated each from the
last 16 training packs using the final checkpoint, with decay 0.9 for the EMA
and the first pack as its initial value. No holdout data entered calibration.
No training-time history of the moving weights was available.

## Frozen checkpoint scores

Each entry is the increase in bits per masked byte over BF16 attention on
the **same weights**. Lower is better. The first two rows each average two
seeds on 315,416 targets. The 151M row averages two checkpoints with different
training schedules from a single seed, on 314,566 targets. Each row uses 128
windows. Each comparison uses the same inputs and masks.

| Training checkpoint | Plain MXFP8 | Per sequence | Fixed | Frozen EMA |
|---|---:|---:|---:|---:|
| 40M, MXFP8 | 0.001218 | 0.001176 | 0.001198 | 0.001109 |
| 40M, BF16 | 0.001389 | 0.001425 | 0.001439 | 0.001388 |
| 151M, MXFP8 | 0.000720 | 0.000591 | 0.000724 | 0.000753 |

All 40M BF16 and native baseline window records reproduced the archived
scores. The 151M models keep their MXFP8 GELU MLP and use separate projections
with BF16 post-RoPE Q/K before packing in both MXFP8 arms. This controls for
the packing boundary. The earlier study used the projected path for native
MXFP8 and has slightly different native scores.

On the MXFP8-trained 40M pair, isolating just K rounding with BF16 attention
gave 0.000872 bits of excess loss. Centering by sequence increased that to
0.000975. Subtracting the sequence mean in BF16 attention without MXFP8
rounding changed loss by about −0.000001. The unchanged 40M weights with
BF16 attention in the last three blocks gave a 0.000573 penalty. Adding
centering in the earlier blocks reduced it to 0.000492. The paired 95%
window interval for that incremental change was [−0.000205, +0.000044].

## Checking the larger model on more text

The 151M checkpoints had another 384 scoring windows available. We tested
the per-sequence mean on them after seeing the first 128 results. Both
models used identical masks and the same checkpoint as in the first pass.

| Windows | Masked targets per checkpoint | Plain MXFP8 penalty | Centered penalty | Paired 95% interval for centered minus plain |
|---|---:|---:|---:|---:|
| First 128 | 314,566 | 0.000720 | 0.000591 | [−0.000306, +0.000049] |
| Remaining 384 | 943,477 | 0.000648 | 0.000714 | [−0.000037, +0.000169] |
| All 512 | 1,258,043 | 0.000666 | 0.000683 | [−0.000074, +0.000107] |

Over all 512 windows, accuracy relative to BF16 fell by 0.0147 percentage
points with plain MXFP8 and 0.0162 points with centering. On the 40M
MXFP8 checkpoints the corresponding drops were 0.0019 and 0.0133 points.

## Where the error goes

We measured all 18 layers on four packed sequences of lengths 538, 920,
2,048 and 4,096 per 40M seed. Each comparison fixes actual Q/K from the
same forward and rounds only K. We evaluate up to 128 evenly spaced queries
against every key using FP32 math. Before measuring logit RMSE, we remove the
mean logit error per query. The table averages each metric equally over
layer–sequence pairs for the MXFP8-trained models.

| Layers | Fraction of K squared norm removed | Logit RMSE, plain → centered | Softmax total variation, plain → centered |
|---|---:|---:|---:|
| First 15 | 1.06% | 0.05309 → 0.05271 | 0.02047 → 0.02035 |
| Last 3 | 9.90% | 0.06796 → 0.06594 | 0.02207 → 0.02126 |
| All | 2.53% | 0.05557 → 0.05492 | 0.02074 → 0.02050 |

Most key energy survives centering. Even in the final three layers, the
mean reduction in softmax total variation was only 3.7%. This limits how
much of the observed rounding error the subtraction can address here.

## Backward and AdamW

We replayed 16 other windows per MXFP8-trained 40M seed, resetting the
weights and fused AdamW history before each comparison. The benchmark
retains FP32 dQ accumulation and uses the same centered MXFP8 bytes in
forward and backward. The default probe treats the sequence mean as a
constant. The explicit derivative subtracts mean dK per segment from dK at
the BF16 boundary, using FP32 for the reduction. Both versions produced
identical forward loss on each update.

| Policy | Gradient relative L2 | AdamW step relative L2 |
|---|---:|---:|
| Plain MXFP8 | 12.42% | 6.48% |
| Per sequence, detached | 12.22% | 6.43% |
| Per sequence, explicit derivative | 12.24% | 6.43% |
| Fixed | 12.26% | 6.52% |
| Frozen EMA | 12.60% | 6.63% |

These are means of per-seed medians relative to BF16 attention. The
experiments measure frozen quality and isolated updates. They establish
neither training convergence nor speed. The probes shared the GPUs with
ongoing convergence jobs. No public attention behavior changed.

## Reproduction

Run from the repository root with the matching original byte corpus and
checkpoint paths. Use a separate output path for each seed or schedule.

```bash
python -m benchmarks.study_bidi_center "$MX40" "$CORPUS" probe.json --updates 16
python -m benchmarks.study_bidi_center "$MX40" "$CORPUS" local.json --local --windows 1 --arms panels sequence static
python -m benchmarks.study_bidi_center "$BF40" "$CORPUS" bf.json --local --arms bf16 panels sequence static ema
python -m benchmarks.study_bidi_center "$MX151" "$CORPUS" encoder.json --encoder
python -m benchmarks.study_bidi_center "$MX151" "$CORPUS" confirm.json --encoder --start 128 --windows 384 --arms bf16 panels sequence
```

The archive uses the same names followed by seed (923 or 927) or schedule
(`reference` or `both`). For each interval we averaged paired negative
log-likelihood differences across checkpoints by window, then resampled
the same window indices across models 10,000 times using NumPy seed
20261219. We divided each resampled sum by its resampled target count and
ln(2) and took the 2.5th and 97.5th percentiles. The intervals describe
variation over this text and do not measure variation over training seeds.
