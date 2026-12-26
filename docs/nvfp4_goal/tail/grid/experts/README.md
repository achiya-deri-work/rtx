# Does combining four experts compound NVFP4 noise?

**With the trained router weights, the combination reduced error variance and modestly improved relative error.** Adding outputs without weights increased absolute error. There was no evidence of an error explosion from normalized routing.

[Per-layer and per-seed results](summary.csv) · [Probe](../../../../../benchmarks/tail_expert_sum.py) · [Checkpoint study](../../../trained_inference/transfer/README.md)

| Optimizer | Experts retained | Error variance vs strongest | Relative RMS error | Error power vs diagonal | Signal power vs diagonal |
|---|---:|---:|---:|---:|---:|
| Muon | 1 | 100% | 15.59% | 1.000 | 1.000 |
| Muon | 2 | 57.2% | 14.82% | 1.007 | 1.108 |
| Muon | 3 | 41.5% | 14.50% | 1.011 | 1.159 |
| Muon | 4 | 33.1% | 14.35% | 1.012 | 1.185 |
| AdamW | 1 | 100% | 8.01% | 1.000 | 1.000 |
| AdamW | 2 | 60.9% | 7.77% | 1.039 | 1.125 |
| AdamW | 3 | 44.7% | 7.72% | 1.050 | 1.162 |
| AdamW | 4 | 35.8% | 7.70% | 1.055 | 1.181 |

## Measurement

Use the six 600-update checkpoints of the 82M model, three per optimizer. It has six blocks, width 768, 32 routed H128 experts and an H768 shared expert. At each layer capture the actual input and routing decisions for all 16 held-out batches of 8,192 tokens. Exclude the shared expert and residual. For each token, use the actual NVFP4 routed kernel with one-hot route weights to recover the four expert outputs individually. Recombining with the original weights reproduced the normal routed kernel within 4.1 × 10⁻⁸ relative RMS across all layers and batches. The FP32 reference uses the same BF16 input and learned weights widened to FP32 for both products and SiTU. TF32 is disabled.

Keep the largest one, two, three or four router weights and renormalize within the retained subset. This is a local measurement with the original inputs and assignments fixed. It cannot predict the result of retraining a top-one model, changing the load balance, adding the shared path, or letting upstream differences change later routes.

For each expert, let eᵢ be NVFP4 output minus its FP32 reference. The measured error power is the mean square of Σ wᵢ eᵢ. The diagonal term is the mean of Σ wᵢ² eᵢ². Their difference is the cross term, including any bias. The same calculation for FP32 outputs gives signal power. The signal reinforces more than the errors, so relative RMS improves. The raw unweighted sum of four errors had **2.83×** the strongest single expert’s error power with Muon and **1.87×** with AdamW. The actual normalized weights prevent this growth.

Each metric is computed within a seed across all six layers and batches before taking the three-seed mean. Error variance uses the mean within-batch, within-layer variance across tokens and channels. Relative RMS is the square root of pooled error power divided by pooled reference power. All 36 layer-checkpoint comparisons improved relative RMS from one to four. Absolute output magnitudes differ substantially between optimizers, so these percentages alone cannot rank training quality.
