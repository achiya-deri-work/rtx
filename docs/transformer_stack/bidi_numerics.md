# Where bidirectional MXFP8 attention loses accuracy

19 December 2026 · two RTX 5090s · PyTorch 2.14.1+cu132 · working tree based on `9ecfce2`

[Window scores, layer diagnostics, AdamW comparisons and training traces](bidi_numerics.json.gz)

**The largest single forward error came from rounding K.** Keeping the last
three attention layers in BF16 reduced the mean loss penalty from 0.00103 to
0.00046 bits per masked byte in two short training continuations. This kept
about 81% of the measured speedup above BF16. The common BF16 scores differed
by less than 0.00010 bits in each continuation. For an already trained encoder,
changing just the evaluation policy is worth trying first.

These are packed masked-byte models with 18 layers, eight 64-wide bidirectional
heads, 16,384 tokens per update and sequence lengths up to 4,096. Each switch
changes the attention operation. The projections, Q/K RMSNorm, RoPE, scale,
MLP, optimizer and data recipe stay fixed within each comparison. The policy is
a benchmark option. No default changed.

## Frozen checkpoint replay

The 40.26M models trained for 16,384 updates with the projection-free
`rtx.mxfp8_flash_attention` path. Each column compares the same checkpoint
and masks with BF16 attention. Positive deltas mean higher loss. All 128
windows and 315,416 masked targets reproduced the original native and BF16
scores per window for both seeds.

| Arithmetic change | Δ bits, seed 923 | Δ bits, seed 927 |
|---|---:|---:|
| Round Q alone | +0.000138 | +0.000255 |
| Round K alone | +0.000808 | +0.000937 |
| Round V alone | +0.000098 | +0.000064 |
| Round Q/K in 32 × 32 squares | +0.000921 | +0.001237 |
| Round Q/K in 1 × 32 rows | +0.000922 | +0.001154 |
| Round Q/K/V in squares | +0.001109 | +0.001300 |
| Native MXFP8 attention | +0.001040 | +0.001396 |
| Native MXFP8 except last three layers | +0.000543 | +0.000602 |

The first six probes decode the rounded operands and use the same BF16
attention kernel. Native MXFP8 also rounds the exponentials entering PV
and uses a different reduction order. The last difference cannot isolate
probability rounding by itself. The individual errors are nonadditive.

Of six contiguous groups of three, blocks 15–17 gave the largest loss
reduction on both checkpoints. We selected this group on the same text
used for the table. An exploratory 48-window sweep also checked individual
late blocks and suffixes of one to six blocks. Only aggregate scores survive
for that sweep because its output filenames collided. The archive preserves
the separate process logs' scores under `exploratory_first_48`. The 128-window
studies have independent per-arm data.

### Larger encoder check

Two [151M encoder](convergence.md) checkpoints from **one seed**, trained
with different MXFP8 schedules, were rescored on their first 128 holdout
windows (314,566 targets). All attention modes kept the same MXFP8 GELU MLP.
The native scores reproduced the original window records exactly.

| Checkpoint | BF16 attention | Native MXFP8 | Last three BF16 |
|---|---:|---:|---:|
| Separate QKV, default backward | 0.302267 | 0.302990 | 0.302725 |
| Combined QKV, local dK/dV | 0.302967 | 0.303673 | 0.303346 |

This checks evaluation precision at larger width. Both rows use projected
attention. Neither row trains the larger encoder under the mixed policy.

## Backward and optimizer

The local probe freezes real Q, K, V and upstream gradients from the trained
models. It covers layers 0, 5, 11 and 17 and sequences of 538, 920, 2,048 and
4,096 tokens per seed. The dense FP32 diagnostic runs two heads at a time.
Production training keeps linear attention storage and FP32 dQ accumulation.
The decoded model of native backward differed from the real kernel by at
most 0.182% relative L2 across those dQ, dK and dV comparisons.

| Local gradient experiment | Median dQ error, 923 / 927 | Median dK error, 923 / 927 |
|---|---:|---:|
| Native versus FP32 reference | 6.91% / 7.08% | 6.44% / 6.46% |
| Match delta to the replayed probability and dP product | 6.81% / 7.04% | 6.46% / 6.49% |
| BF16 dS operand | 6.30% / 6.05% | 5.79% / 5.53% |
| Matched delta and original K | 4.81% / 4.71% | 4.94% / 4.70% |
| Matched delta and original Q/K | 3.64% / 3.69% | 3.13% / 2.86% |

All alternatives in this table are arithmetic simulations. Compare the
last two rows to matched delta to isolate the effect of widening K or Q/K.
The native correction already uses the decoded dO operand. A full additional
delta pass has little support here. Widening dS looks more useful if more
backward precision is needed.

For each of 16 separate diagnostic windows per seed, we restored identical
FP32 parameters, AdamW moments and counters, clipped the global gradient
norm at 1 and took one fused AdamW step. The table reports median relative
L2 of the actual parameter change against BF16 attention. The two projected
variants gave identical forward losses. Directly comparing their updates
gave 1.43% and 1.48% relative error. Distances to BF16 do not add.

| Attention | Seed 923 | Seed 927 |
|---|---:|---:|
| MXFP8 panels | 6.36% | 6.60% |
| Projected, retain prologue input | 6.48% | 6.69% |
| Projected, reconstruct from output | 6.56% | 6.74% |
| Panels with final three BF16 | 5.26% | 5.49% |

## Matched 512-step continuations

Each branch started with the same trained MXFP8 checkpoint and optimizer
state for its seed. We continued with fresh windows from the original
permutation, 15% masking and the terminal learning rate of 0.00004. Each
branch saw the same packs in the same order. The branches saw 1,258,023
targets for seed 923 and 1,258,206 for seed 927. All parameters and moments
remained finite. Common scoring runs BF16 attention on each branch's weights.

| Seed | Training attention | Native bits | Common bits | Native accuracy Δ, pp | Speedup |
|---|---|---:|---:|---:|---:|
| 923 | BF16 | 0.441657 | 0.441657 | 0 | 1.000× |
| 923 | MXFP8 | 0.442755 | 0.441647 | −0.0495 | 1.087× |
| 923 | Last three BF16 | 0.442233 | 0.441747 | −0.0159 | 1.070× |
| 927 | BF16 | 0.443199 | 0.443199 | 0 | 1.000× |
| 927 | MXFP8 | 0.444163 | 0.443294 | −0.0086 | 1.097× |
| 927 | Last three BF16 | 0.443549 | 0.443195 | −0.0117 | 1.079× |

The speedups are medians of paired CUDA event time ratios over 480 updates
per branch after dropping 32. All six permutations of the three branches
rotate on each device. Timings include forward and backward graph replay,
clipping and fused AdamW. They exclude input generation and transfer,
capture and scoring. The measurements describe the interleaved training trace.

| Seed | Attention | Median / p95 / p99 ms | Tokens/s from mean time |
|---|---|---:|---:|
| 923 | BF16 | 79.52 / 89.72 / 89.89 | 205,566 |
| 923 | MXFP8 | 73.13 / 79.93 / 80.28 | 223,854 |
| 923 | Last three BF16 | 74.25 / 81.71 / 82.02 | 220,447 |
| 927 | BF16 | 76.99 / 86.21 / 86.30 | 212,421 |
| 927 | MXFP8 | 70.12 / 76.35 / 76.54 | 233,315 |
| 927 | Last three BF16 | 71.38 / 78.03 / 78.16 | 229,441 |

Two short continuations cannot establish full-training equivalence. The
40M checkpoints share a holdout and the larger checkpoints share a seed.
No conclusion about vision accuracy, causal decoding or GQA follows here.

## Reproduction

Run each command at the repository root with the matching checkpoint and
byte corpus. The archive includes the exact study scripts before lint cleanup
under `measured_scripts`, along with checkpoint and corpus hashes. No weights
or text are included. Use a separate output path per seed. The optional full retraining
command checks the initialization and final training stream digests and
writes a new checkpoint beside the report.

```bash
python -m benchmarks.study_bidi_numerics "$CKPT" "$CORPUS" forward.json --windows 128
python -m benchmarks.study_bidi_gradients "$CKPT" "$CORPUS" gradients.json --updates 16 --wide 15 16 17
python -m benchmarks.study_bidi_tail "$CKPT" "$CORPUS" fork.json --steps 512
python -m benchmarks.study_bidi_tail "$ENCODER_CKPT" "$CORPUS" large.json --encoder --windows 128
python -m benchmarks.study_bidi_tail "$CKPT" "$CORPUS" full.json --arms tail_3 --retrain
```

In the archive, `wide_15` and `tail_3` select the same final three blocks.
The continuation keys are training policy followed by scoring policy.
History rows contain bits, pre-clip gradient norm and milliseconds.
