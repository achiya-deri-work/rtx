# Sharing an MXFP8 RMSNorm output across SwiGLU projections

19 December 2026 · two RTX 5090s · Torch 2.14.1+cu132 · SM120

[Training curves, checksums, per-layer errors and AdamW replay](square_mlp.json.gz) ·
[Previous RMSNorm measurements](rms_mlp.md)

For packed vision, square scaling looks worth testing in a native kernel.
For the decoder, favor the current directional path until a speed or
memory measurement justifies the short-run loss gap. Keeping the current
row payload and repacking it for dW is a promising alternative.

## What changed

For Z = RMSNorm(X) after the learned affine and BF16 rounding, the
directional baseline packs 32 consecutive features per token for gate/up
and its recomputation. For gate/up dW it independently packs 32 consecutive
tokens per feature from the original Z. Square scaling gives each tile of
32 physical packed rows by 32 features a single power-of-two E8M0 scale.
The same E4M3 values can then feed both orientations. Tiles can span
examples. X stays BF16. RMSNorm backward still uses the original input.
Weights, SwiGLU product, attention, loss and optimizer keep their existing
precision and recipes.

The benchmark emulates storage by decoding the square payload to BF16,
using a straight-through derivative, then invoking the usual compiled RTX
training stack. This isolates the arithmetic from kernel engineering. The
emulation keeps a dense temporary and does extra work. Its timings and
memory use cannot predict a native implementation. The current
`checkpointed` policy already saves no Z across layers, so a saved square
payload would cost extra memory versus checkpointing. Its potential
benefit is avoiding reconstruction and repeated quantization.

On both 8,192 and 16,384 rows at width 1,536, a synthetic stress test
fed actual shared bytes into the RTX CuTe kernels. It expanded each
scale across the 32 rows for forward, then transposed the payload and
expanded the same scale across 32 features for dW. The MLP output,
packed hidden values and hidden scales matched the emulation byte for
byte. Gate/up dW matched exactly with a fixed synthetic left operand.
These tests use the existing GEMMs and explicit layout conversions.
The targeted square and RMSNorm suite passed 22 tests on SM120.

## Matched 600-step training

The [packed training study](training_memory.md#short-training-checks)
describes both models, data and optimizer. The 307M ViT uses 16 images
and 16,384 patches per update. The 321M byte decoder uses 8,192 tokens.
Each pair matched initialization, training order digests, LR at every step,
corpus, geometry and held-out counts. Seed 923 reuses that study's
`recompute` control. Seed 924 runs both arms afresh. The archived control
lacks a per-run source fingerprint. Each checkpoint was also evaluated
through the same BF16 stack to isolate training drift from evaluation
rounding. Validation covers 3,925 images or 196,472 byte targets.

| Task | Seed | Directional loss | Square loss | Directional accuracy | Square accuracy | Common BF16 loss, directional / square |
|---|---:|---:|---:|---:|---:|---:|
| Imagenette | 923 | 1.38994 | 1.39234 | 53.10% | 53.17% | 1.38980 / 1.39224 |
| Imagenette | 924 | 1.70797 | 1.56673 | 41.71% | 46.11% | 1.70815 / 1.56605 |
| FineWeb | 923 | 1.54739 | 1.55328 | 54.28% | 54.17% | 1.54687 / 1.55260 |
| FineWeb | 924 | 1.54370 | 1.55159 | 54.26% | 54.21% | 1.54334 / 1.55097 |

ViT top-1 moved by +0.08 and +4.41 percentage points (mean +2.24,
sample SD 3.06 points). Both arms did worse on the second seed.
The spread is too wide to credit square scaling with an accuracy gain.

Decoder loss rose by 0.00689 nats per byte on average (sample SD 0.00141),
or about 0.69% higher perplexity. Common BF16 evaluation retained a 0.00668
gap. Two seeds and 600 updates can detect a short-run concern but cannot
establish a persistent convergence penalty or equivalence.

## Same inputs and upstream gradients

At the seed-923 square checkpoint, the directional model supplied each
block's residual and upstream derivative from the first validation batch.
Each isolated MLP received those same tensors and trained parameters.
Entries are mean per-layer relative L2 percentages. The denominator is
the directional tensor norm. The last column compares both methods to a
dense BF16 MLP with FP32 SiLU and product before the hidden BF16 cast.

| Tensor | ViT square vs directional | Decoder square vs directional | Error vs BF16, ViT / decoder (both methods rounded) |
|---|---:|---:|---:|
| MLP output | 0.00143% | 0.00327% | 1.15% / 2.76% |
| Residual input gradient of MLP branch | 0.00492% | 0.00601% | 4.12% / 5.75% |
| RMSNorm weight gradient | 0.00037% | 0.00417% | 3.29% / 4.96% |
| Gate dW | 0.00128% | 0.00491% | 4.34% / 5.22% |
| Up dW | 0.00184% | 0.00448% | 4.08% / 4.95% |
| Down dW | 0.00054% | 0.00492% | 1.96% / 5.32% |

E8M0 scaling shifts the exponent. A larger shared scale usually leaves
the same three significand bits for normal E4M3 values. Differences
appear near the subnormal range. Infinity rounding keeps each tile peak
within 448. Across all 29 layers, 16,179 of 528,482,304 decoded values
changed versus row packing (31 per million), and 53,730 changed versus
column packing (102 per million). An additional 1,052 and 4,409 values,
respectively, rounded to zero. Repacking the decoded square into either
orientation preserved all decoded values on these batches.

A CPU stress check used 2,048 RMS-normalized Gaussian rows, seed 884,
unit affine and BF16 outputs. Replacing the upper-left element of every
32×32 tile with 32 zeroed an extra 268 of 3,047,424 neighboring elements
at width 1,536 relative to row packing. A deliberately extreme 256
zeroed an extra 2,296. The largest observed magnitudes in the real
batches were 9.25 for ViT and 6.4375 for the decoder.

## Full-stack replay

Each of the first six validation batches starts from the same step-600
square-trained FP32 parameters and AdamW moments. We compare raw gradients
and actual FP32 parameter deltas after global clipping at 1 and one fused
AdamW step at the final LR. Entries are median relative L2 percentages
against directional MXFP8. The repeat measures variation from running the
same stack twice. The row control decodes row-scaled Z and repacks it
along tokens for dW. It preserves forward logits exactly in both models.

| Arithmetic | ViT logits | ViT gradient | ViT update | Decoder logits | Decoder gradient | Decoder update |
|---|---:|---:|---:|---:|---:|---:|
| Directional repeat | 0% | 0.096% | 0.079% | 0% | 1.435% | 0.759% |
| Row then repack | 0% | 0.094% | 0.081% | 0% | 1.448% | 0.764% |
| Square | 0.0045% | 0.105% | 0.139% | 0.371% | 3.722% | 2.174% |

The decoder amplifies small local perturbations. The 2.174% measures a
change of update direction and magnitude relative to directional MXFP8.
Against the full BF16 stack, directional and square updates differ by
3.429% and 3.422% respectively on the decoder, and 3.229% and 3.229%
on ViT. These comparisons share a single optimizer history. The row
control has replay evidence only.

## Reproduction

Use the datasets and environment from the training study. Run with seeds
923 and 924. For the decoder substitute `lm` and the FineWeb NPY path.
A snapshot is only needed for the square replay at seed 923.

```bash
python -m benchmarks.train_memory_budget vit "$IMAGENETTE_ROOT" recompute dir.json --seed 923
python -m benchmarks.train_memory_budget vit "$IMAGENETTE_ROOT" square_probe sq.json --seed 923 --snapshot sq.pt
python -m benchmarks.square_mlp_replay vit "$IMAGENETTE_ROOT" sq.pt replay.json
python -m pytest -q tests/test_square_mlp_probe.py
```
