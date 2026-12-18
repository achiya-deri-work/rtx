# Does reusing MXFP8 activations change an AdamW step?

18 December 2026. RTX `da1362a`, Torch 2.15.0+cu132, two RTX 5090s. [Summary](summary.json) · [Per-step measurements, training curves and validation scores](records.json.gz)

## Same weights, same AdamW moments, same examples

The two [152M FineWeb-Edu checkpoints](../byte_attention/fineweb/README.md) were trained with BF16 attention and gated GELU. For each checkpoint, 32 independent, previously unused packed windows supplied 16,384 positions each. Every arm started every step from that checkpoint, including FP32 weights, AdamW moments, step count and the final learning rate of 0.00003. The encoder used 15% masking with training corruptions. The decoder used next-byte prediction. There were 78,589 and 523,689 targets respectively. Each BF16 repeat produced identical gradients and updates under deterministic execution.

These are medians of `||candidate − reference||₂ / ||reference||₂` across windows. The model-wide norm combines all parameters. Gradients include global clipping at 1. Updates are actual FP32 parameter differences after AdamW, including weight decay. Each row changes one boundary at a time. Attention and projection math stay BF16 throughout.

| Change | Encoder gradient | Encoder update | Decoder gradient | Decoder update |
|---|---:|---:|---:|---:|
| Row MXFP8 Q/K output and backward vs BF16 | 7.35% | 4.01% | 3.92% | 2.65% |
| Square MXFP8 Q/K output and backward vs BF16 | 7.34% | 4.03% | 3.97% | 2.65% |
| Square MXFP8 output with original-input derivative vs BF16 | 7.29% | 3.98% | 3.94% | 2.60% |
| **Reconstruct Q/K backward only, same square forward** | **1.00%** | **0.71%** | **0.58%** | **0.57%** |
| Packed GELU product for down-weight gradient only | 1.03% | 0.46% | 0.80% | 0.44% |
| Packed GELU product in forward and down-weight gradient | 3.55% | 1.88% | 2.83% | 1.68% |

The fourth row directly compares the two square runs, with bit-identical forward logits. Subtracting the preceding percentages would give the wrong quantity. The control routes the exact same forward values through the derivative of the unquantized prologue, retaining its original inputs. The test reconstructs the normalized inputs using the packed outputs and FP32 inverse RMS. The 95th percentile update difference was 0.84% for the encoder and 0.65% for the decoder. Across the affine parameters alone the median differences were 1.48% and 1.53%. Small model-wide errors can hide larger changes to particular tensors.

Row scaling uses 32 adjacent features. Square scaling uses the actual training prologue with 32-token by 32-feature groups within sequence boundaries. Both decode to BF16 for the same attention call. This deliberately separates the Q/K experiment from changes to V, softmax, attention backward kernels and the output projection.

## Fresh encoder training

Four paired seeds (841–844), nine arms each. Every 40,261,520-parameter model has 18 layers, eight D64 heads, width 512 and gated width 768. Each arm trains from scratch on 512 batches of 4,096 packed FineWeb-Edu positions with a 1,024-position segment bound. Within each seed the initialization and full token, target, RoPE position and offset hashes match. The AdamW peak learning rate is 0.0004 with the existing byte training schedule. CUDA graphs replay forward and backward. The same 39,125 fully masked targets in 64 held-out windows are scored for every run.

The common BF16 scorer evaluates all weights with BF16 Q/K and a BF16 gated output using the activation they were trained with. Positive deltas mean higher loss than the corresponding BF16 training control. Values are bits per masked target. Results measure early training over 2,097,152 positions per model. The four seeds share one evaluation set.

| Boundary | Common BF16 score | Mean Δ | Δ seed 841 | Δ seed 842 | Δ seed 843 | Δ seed 844 |
|---|---:|---:|---:|---:|---:|---:|
| Q/K BF16, gated GELU | 2.00246 | — | — | — | — | — |
| Square Q/K, original-input derivative | 1.99334 | −0.00913 | +0.01562 | −0.00204 | −0.00345 | −0.04663 |
| Square Q/K, reconstructed backward | 1.99447 | −0.00799 | +0.00074 | +0.00220 | +0.00189 | −0.03677 |
| SwiGLU BF16 | 2.00984 | — | — | — | — | — |
| SwiGLU saved only | 2.00989 | +0.00004 | −0.00412 | −0.00202 | +0.00396 | +0.00235 |
| SwiGLU both | 2.00651 | −0.00334 | −0.00014 | −0.00289 | −0.00656 | −0.00375 |
| SiTU BF16 | 2.00660 | — | — | — | — | — |
| SiTU saved only | 2.00998 | +0.00338 | −0.00524 | −0.00166 | +0.01019 | +0.01024 |
| SiTU both | 2.02295 | +0.01636 | +0.02029 | +0.00212 | +0.01123 | +0.03178 |

The Q/K mean depends heavily on seed 844. The other three reconstructed runs scored slightly worse than BF16. The difference between the reconstructed and original-input derivatives averaged +0.00114 bits, with mixed signs. These short runs do not establish long-run equivalence.

For the gated product, start with SwiGLU. All four seeds finished slightly ahead of their BF16 controls when using MXFP8 in both directions. SiTU finished behind its own control on all four seeds. Scoring each run at its training precision gave the same qualitative outcome, with mean deltas of −0.00335 and +0.01640 bits respectively. This result concerns sensitivity to storage, not an overall ranking of the activations.

We also took the final BF16 model for each seed and activation and reset weights and optimizer moments for each of 16 masked validation batches. These extra steps were discarded after measuring their updates. Across 64 probes per activation, the immediate perturbations were similar even though the training curves diverged.

| Activation | Saved only, full update | Saved only, down weights | Both, full update | Both, down weights |
|---|---:|---:|---:|---:|
| SwiGLU | 0.440% | 1.053% | 0.693% | 1.169% |
| SiTU | 0.438% | 1.049% | 0.682% | 1.160% |

## What the gated experiment stores

The test quantizes the **product** after gating, once per 32 adjacent hidden features, using E4M3 with a power-of-two E8M0 scale rounded up to fit the maximum. SwiGLU and SiTU use the same BF16 input projections and FP32 pointwise math. SiTU uses caps 4 and 25, as in the [RTX SiTU recipe](../nvfp4_mlp.md). Each activation has its own BF16 control. The existing GELU checkpoint retains the original BF16 pointwise arithmetic.

* **Saved only** feeds BF16 to the forward down projection, then uses the packed hidden for its weight gradient. Forward logits match the control for every reset probe.
* **Both** feeds the decoded packed product to that projection and reuses the same bytes for its weight gradient. The down projection input gradient uses the original weight in every arm. Gate and up derivatives retain their ordinary inputs. Global gradient clipping can redistribute a change in one gradient to other parameters.
* **Storage** falls from 64 to 33 bytes per 32 hidden elements, a 48.44% reduction for this saved tensor. The [numerical reference](../../benchmarks/_activation_storage.py) creates temporary dense tensors for packing and decoding. It measures numerical effects only. It makes no claim about peak VRAM, bandwidth or throughput. The existing RTX MLPs already support packed forward intermediates and normally recompute intermediates for backward.

### Does bounding the range help?

We applied both functions to identical gate and up projections from the BF16 GELU checkpoints across all 17 layers and four packed windows each. This diagnostic isolates the activation formula on fixed inputs. The checkpoints were trained with GELU. Relative error is measured between the decoded MXFP8 product and the FP32 product of the same activation.

| Model | SwiGLU peak | SiTU peak | SwiGLU relative L2 | SiTU relative L2 |
|---|---:|---:|---:|---:|
| Encoder | 404.33 | 84.12 | 2.634% | 2.648% |
| Decoder | 328.50 | 67.71 | 2.643% | 2.644% |

The caps cut extreme magnitudes. Each group already has an independent exponent, so shrinking a peak does not guarantee a smaller relative error. The choice of activation also changes the model function.

## Reproduce

Use the original BF16 checkpoints and token cache from the [FineWeb-Edu study](../byte_attention/fineweb/README.md). Set `BASE` to the directory containing `bidi841` and `causal841`, and `CORPUS` to the matching `fineweb.npy`. The scripts only read those inputs. Use a fresh output directory.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
OUT=$(mktemp -d)
for t in bidi causal; do
    ckpt="$BASE/${t}841/$t/bf16/last.pt"
    python -m benchmarks.check_activation_state --checkpoint "$ckpt" --corpus "$CORPUS" \
        --output "$OUT/det_$t.json"
    python -m benchmarks.check_gated_range --checkpoint "$ckpt" --corpus "$CORPUS" \
        --steps "$OUT/det_$t.json" --output "$OUT/range_$t.json"
done
for seed in 841 842 843 844; do
    python -m benchmarks.train_activation_state --seed "$seed" --corpus "$CORPUS" \
        --output "$OUT/train_$seed.json"
done
python -m benchmarks.report_activation_state "$OUT" "$OUT/report"
```

Recompute the summary from the archived evidence without checkpoints or a GPU with
`python -m benchmarks.report_activation_state docs/activation_state/records.json.gz /tmp/rtx-activation-summary`.
Run the small independent format and gradient checks with `python -m pytest tests/test_activation_state.py`.
