# Frozen bidirectional E128 inference

**At 32,768 tokens NVFP4 reached 1.144–1.162× packed MXFP8 and 1.431–1.486× BF16.** On the same trained weights, the NVFP4 switch raised held-out loss by 0.00170 nats per hidden byte for the AdamW checkpoint and 0.00404 for Muon plus AdamW. Every paired timing group favored NVFP4, and every shape had higher NVFP4 loss than MXFP8.

[Method and reproduction](protocol.md) · [Full results and latency percentiles](paired.csv) · [Training comparison](../README.md) · [Loss breakdown](../../masked_penalty.md)

## Changing-input graph replay

Each row holds the learned weights fixed. Both low-precision paths pack QKV, O, the shared SiTU and the top-four routed SiTUs. The four D768 blocks retain BF16 bidirectional attention, QK RMSNorm and FP32 RoPE. The two checkpoints came from seed 741 after 1,500 NVFP4 updates. AdamW ran on GPU 0 and Muon with AdamW on GPU 1. Differences between rows can reflect both hardware and learned weights.

| Checkpoint | Batch × length | MXFP8 → NVFP4 p50, ms | vs MXFP8 | vs BF16 | Loss Δ vs MXFP8 | Accuracy Δ, pp |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 1 × 128 | 1.210 → 1.119 | 1.082× | 1.139× | +0.00317 | +0.025 |
| AdamW | 1 × 512 | 1.646 → 1.547 | 1.063× | 1.132× | +0.00127 | −0.071 |
| AdamW | 8 × 512 | 2.575 → 2.310 | 1.115× | 1.328× | +0.00202 | −0.001 |
| AdamW | 16 × 512 | 3.800 → 3.323 | 1.144× | 1.427× | +0.00165 | −0.053 |
| AdamW | 64 × 512 | 12.653 → 10.885 | 1.162× | 1.486× | +0.00170 | −0.071 |
| Muon | 1 × 128 | 1.371 → 1.282 | 1.073× | 1.132× | +0.00785 | −0.254 |
| Muon | 1 × 512 | 1.773 → 1.675 | 1.059× | 1.124× | +0.00446 | −0.186 |
| Muon | 8 × 512 | 2.835 → 2.541 | 1.115× | 1.301× | +0.00450 | −0.143 |
| Muon | 16 × 512 | 4.078 → 3.647 | 1.118× | 1.366× | +0.00458 | −0.153 |
| Muon | 64 × 512 | 13.143 → 11.491 | 1.144× | 1.431× | +0.00404 | −0.123 |

Latency includes the input copy and full model through logits. Each paired comparison has 16 samples per format, each averaging 16 distinct batches. Speed is the median of four group ratios. The loss and accuracy figures cover 19,667 masked targets at 128 tokens and 78,848 at all other shapes. Every sample has independent Sinkhorn reductions. QB and exact repair share a pool across the batch. Different pool sizes can affect predictions.

## Storage, tuning and checks

The snapshot occupied 89.92 MiB for NVFP4, 163.75 MiB for MXFP8 and 316.33 MiB for BF16. This saves 45.1% relative to MXFP8 for model storage. At 32K the additional peak allocation during a warm eager call was about 551 MiB for NVFP4, 558 MiB for MXFP8 and 1,171 MiB for BF16. These figures exclude compiled graph pools.

Both boards selected inline gated products at four and sixteen assignments per expert. They used register-based gates with scatter and grouped scales for 128, 256 and 1,024 assignments. Cumulative first calls across all five shapes took 89–101 s for NVFP4 and 243–247 s for MXFP8. In a fresh process with cached choices these took 18–29 s and 14 s respectively. The search spaces and order of first calls differ. Tuning and graph compilation are excluded from replay timing.

Both training histories reproduced exactly before exporting the checkpoints. Restarts retained the same winners, journals, expert plans, model storage and eager logits. CUDA graph outputs matched compiled logits exactly on each of 16 changing batches per case before and after timing. The first batch's eager-to-compiled logit difference reached 5.44% relative L2 on MXFP8 and 4.66% on NVFP4. The quality table uses compiled inference. Frozen expert packing differs from the directional weight publication used in training.

[AdamW cold](maskedqual0.cold.json) · [AdamW replay](maskedqual0.timed.json) · [Muon cold](maskedqual1.cold.json) · [Muon replay](maskedqual1.timed.json)
