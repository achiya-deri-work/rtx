# Per-token gain correction for packed MXFP8 attention

19 December 2026 · two HOME RTX 5090s · Torch 2.14.1+cu132 · tree based on `9ecfce2`

[Raw scores, training traces, AdamW comparisons and source hashes](bidi_gain.json.gz)

**K-only correction is the best speed and accuracy trade-off in these short runs.**
It reduced the mean loss gap to BF16 by 60% while adding 1.5% to uncorrected
MXFP8 step time. Correcting both Q and K reduced the gap by 69% at 5.9%
extra step time. Both policies are private experiments. Public defaults are unchanged.

## What the kernel does

For each head vector x and its decoded MXFP8 representation z, fit
`gain = dot(x,z) / dot(z,z)`, with gain 1 for a zero decoded vector.
This minimizes squared reconstruction error along the direction z. Gains
do not change the direction or restore lost components. The Triton packer
uses the actual rounded E4M3 bytes and 32 × 32 E8M0 scales. It computes
the fit in FP32 and writes one FP16 scalar per corrected token and head.
The RMSNorm–RoPE version fits the FP32 rotated vector before any BF16 store.
The projection-free version accepts post-RoPE BF16 inputs. Neither creates
a full decoded buffer in device memory.

Forward multiplies each score by the key gain and optionally the query gain
in FP32 before softmax. Backward replays those scores, treats the fitted
gains as constants, and applies their product to dS before the shared MXFP8
round for dQ and dK. dV uses the corrected probabilities. dQ still accumulates
in FP32. For output-based prologue reconstruction, the original Q/K bytes and
scales are unchanged. The private entry points in
[`rtx/_mxfp8_gain.py`](../../rtx/_mxfp8_gain.py) cover packed self-attention.

At 16,384 tokens and eight heads, K-only stores 256 KiB per layer.
Correcting both stores 512 KiB. Across 18 layers these add 4.5 and 9 MiB
of saved gains respectively. These are payload sizes, not peak memory measurements.

## Matched 512-step training

Both 40.26M checkpoints had already trained for 16,384 steps using MXFP8.
Each fork restored the same weights, AdamW history, clipping threshold of 1
and terminal learning rate of 0.00004. The projection-free arms used identical
packs, 15% masking, 18 layers of MHA64, 16,384 tokens per update and sequence
lengths up to 4,096. Training covered 1,258,023 and 1,258,206 masked targets
for seeds 923 and 927. The stream hashes match the [earlier forks](bidi_numerics.md).
Parameters and optimizer moments remained finite.

The table averages the two seeds. Native scoring uses each arm's own
attention. Common scoring runs BF16 attention on the resulting weights.
Both use the same 128 windows with 315,416 masked targets. All deltas are
relative to the BF16 fork. Negative accuracy deltas are losses in percentage
points. Speedups are means of within-seed median paired step ratios.

| Training attention | Native Δ bits/byte | Common Δ bits/byte | Native Δ accuracy (pp) | Speed vs BF16 |
|---|---:|---:|---:|---:|
| BF16 | 0 | 0 | 0 | 1.000× |
| MXFP8 | +0.001063 | +0.000034 | −0.0151 | 1.091× |
| K gain | +0.000423 | +0.000096 | −0.0141 | 1.076× |
| QK gains | +0.000330 | +0.000073 | −0.0049 | 1.033× |

Most of the gain came from scoring precision. The common BF16 scores do
not establish better learning. QK improved native loss more than K alone on
seed 923. On seed 927 K alone produced a slightly lower loss. Two short
continuations cannot establish from-scratch convergence.

The training loop rotated all 24 execution orders. CUDA events included
graph replay for forward and backward, clipping and fused AdamW. They
excluded input generation, copies, capture and evaluation. Timings include
480 updates per arm after discarding the first 32, with tokens/s from mean
time. These speeds describe training steps in this graph replay workload.

| Seed | Attention | Median / p95 / p99 ms | Tokens/s | Native bits | Common bits |
|---|---|---:|---:|---:|---:|
| 923 | BF16 | 79.59 / 89.75 / 89.90 | 205,551 | 0.441685 | 0.441685 |
| 923 | MXFP8 | 73.19 / 79.97 / 80.36 | 223,800 | 0.442816 | 0.441648 |
| 923 | K | 74.22 / 81.29 / 81.53 | 220,528 | 0.442223 | 0.441718 |
| 923 | QK | 77.39 / 85.60 / 85.83 | 211,430 | 0.442018 | 0.441670 |
| 927 | BF16 | 76.97 / 86.18 / 86.33 | 212,595 | 0.443189 | 0.443189 |
| 927 | MXFP8 | 70.13 / 76.30 / 76.45 | 233,515 | 0.444183 | 0.443295 |
| 927 | K | 71.26 / 77.56 / 77.77 | 229,952 | 0.443496 | 0.443348 |
| 927 | QK | 74.39 / 81.66 / 81.84 | 220,163 | 0.443514 | 0.443350 |

## One-step errors and larger frozen models

On 16 separate diagnostic windows per seed we restored identical FP32
parameters and moments before every fused AdamW update. Relative L2 errors
are means of per-seed medians against BF16. The local reference diagnostics
in the gradient reports check the original MXFP8 baseline. The gain-specific
gradient checks use the independent arithmetic reference in
[`tests/test_mxfp8_gain.py`](../../tests/test_mxfp8_gain.py).

| Attention | Gradient error | AdamW step error |
|---|---:|---:|
| MXFP8 | 12.41% | 6.48% |
| K gain | 8.58% | 4.63% |
| QK gains | 8.19% | 4.33% |

The fused prologue check rescored two 151M checkpoints from one seed on
128 windows (314,566 targets) while keeping the MXFP8 MLP. Mean excess
loss over BF16 attention fell from 0.000714 bits per masked byte to
0.000308 with K and 0.000246 with QK. The original projected path used
each checkpoint's native projection schedule. The new prologue used
separate projections. These are frozen scores and give no training speed
estimate for the fused prologue. No image or causal training claim follows.

## Reproduction

Use distinct output names for each seed and encoder checkpoint. The third
command exercises the fused prologue. Adding `--retrain` to the first command
with a single gain arm starts from the original seeded initialization and
checks the training stream against the original final checkpoint.

```bash
python -m benchmarks.study_bidi_tail "$MX40" "$CORPUS" train.json --steps 512 --arms bf16 panels gain_k gain_qk
python -m benchmarks.study_bidi_gradients "$MX40" "$CORPUS" grad.json --gain --updates 16
python -m benchmarks.study_bidi_tail "$MX151" "$CORPUS" enc.json --encoder --windows 128 --arms bf16 panels gain_k gain_qk
```
