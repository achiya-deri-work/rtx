# Byte-level training with packed RTX attention

The [wide 20M CuTe study](cute20/README.md) compares BF16 FA2, Triton MXFP8, CuTe MXFP8 and K gain over 24 matched runs.

See the [152M FineWeb-Edu training study](fineweb/README.md) and [frozen TinyLlama inference comparison](../tinyllama_attention/README.md) for the larger models.

The [18-layer follow-up](long/README.md) extends training to 8,192 updates and compares both model sizes on additional held-out text.

On two HOME RTX 5090s, twelve fresh TinyStories runs finished 2,048 optimizer steps each. We compared BF16 attention to the private projected MXFP8 training path across two seeds per model. **Masked-byte prediction was nearly tied. Causal MHA had a small, repeatable loss increase with MXFP8.** The GQA advantage varied sharply by seed.

| Held-out task | Parameters | BF16 bits | MXFP8 bits | BF16 accuracy | MXFP8 accuracy |
|---|---:|---:|---:|---:|---:|
| Masked bytes, bidirectional MHA | 13,508,912 | 0.36586 | 0.36654 | 92.26% | 92.22% |
| Next byte, causal MHA | 13,508,912 | 0.90608 | 0.91145 | 80.31% | 80.11% |
| Next byte, causal GQA | 11,149,616 | 0.93129 | 0.92080 | 79.67% | 79.90% |

Bits are cross-entropy in base two per scored target, averaged equally over the two seeds. The encoder sees both sides and is scored only on masked bytes. Its losses cannot be compared directly to the decoders. GQA reduces the KV projection parameter count. The table measures learning, with each model evaluated in its training precision. There was no controlled speed comparison.

![Validation loss and paired differences](learning.png)

## Separating training and scoring precision

For each checkpoint we also recomputed validation with the other attention path, holding every parameter fixed. The final column compares both trained models scored with BF16. A positive delta means higher loss after MXFP8 training. It is particularly useful for causal evaluation because square MX scaling can couple tokens inside one 32-row block before masking.

| Model | Seed | BF16 bits | MXFP8 bits | Δ native | Δ scored in BF16 |
|---|---:|---:|---:|---:|---:|
| Encoder | 841 | 0.36220 | 0.36630 | +0.00409 | +0.00314 |
| Encoder | 842 | 0.36953 | 0.36679 | −0.00274 | −0.00391 |
| MHA decoder | 841 | 0.90699 | 0.91390 | +0.00691 | +0.00625 |
| MHA decoder | 842 | 0.90517 | 0.90899 | +0.00382 | +0.00314 |
| GQA decoder | 841 | 0.96752 | 0.94753 | −0.01998 | −0.02084 |
| GQA decoder | 842 | 0.89505 | 0.89406 | −0.00100 | −0.00168 |

Changing evaluation precision alone explains little of the causal MHA gap. The GQA seed-to-seed change in BF16 loss exceeds the paired precision differences. This short, single-corpus experiment does not establish long-run parity, downstream quality or incremental decoding performance.

## Recipe

The [Ettin paper](https://openreview.net/pdf/d032a0b4ae086329e9f4811f336de73d32ba47e3.pdf) motivates matching encoder and decoder data and using 30% encoder masking followed by 15% during decay. This small adaptation uses bytes, a fixed 1,024-position bound and global attention throughout. It omits Ettin's multi-corpus curriculum and context extension.

- Read the existing [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) first training shard as UTF-8 bytes plus separator 256. Only the encoder can receive mask ID 257. The last 262,144 positions form a fixed holdout. Exclude the entire overlapping story from training. This is a local validation split, with no corpus-wide near-duplicate filtering.
- For each seed, shuffle disjoint 16,384-position windows without replacement. Each run consumes 33,554,432 input positions. Split windows at document boundaries and every 1,024 positions within a long segment. Reset split-half RoPE at each boundary. Pad the **offset vector** to 64 slots by repeating its final entry. The last token in each causal segment has no next-token target. The separator can be a prediction target. This gives 261,768 held-out causal predictions.
- Select encoder targets independently, excluding separators. Replace 80% by MASK, 10% by a random byte and leave the rest unchanged. Validation always hides every selected byte, with fixed 15% selection and 39,300 targets. The rate change at step 1,640 affects training only.
- Six pre-LayerNorm blocks, width 512, eight 64-wide Q heads and either eight or two KV heads. Learned Q/K RMSNorm and query gain, RoPE base 160,000, gated GELU intermediate width 768 and tied input and output weights. All parameters, residuals and optimizer moments are FP32. Matrix products use BF16 except for the MXFP8 attention recipe. Both paths keep FP32 dQ accumulation.
- BF16 uses the dense Q/K prologue followed by `rtx.flash_attention`. MXFP8 uses `packed_projected_attention` schedule 8, including square scaling and projection backward. Both use fixed settings with tuning disabled. Forward and backward replay as a CUDA graph. AdamW runs outside the graph with β = (0.9, 0.95), decay 0.1 on matrices, global norm clipping at 1, 128-step warmup to 0.0004, then a plateau and 409 steps of cosine decay to 0.00004.
- Torch 2.15.0+cu132, RTX revision `198d1b1`. Seed 841 ran from the workspace on GPU 0 for BF16 and GPU 1 for MXFP8. Local dW search and BF16 scratch experiments were present. The changed scratch rules require other shapes. Seed 842 swapped GPUs and used an isolated archive of that revision plus the same training script. Both seeds used identical validation examples. The training and initialization hashes matched within every pair. All final weights and both moments for all 50 parameter tensors per checkpoint were finite.

## Reproduction

Use two idle SM120 devices and a fresh output root. Prepare the token cache once through the existing decoder trainer or run the commands sequentially on first use. The trainer downloads the shard if absent. The [summary](summary.json) includes the cache hash, script hash, pairing hashes, validation curves and cross-scoring results.

```bash
out=research_data/byte_attention_reproduction
for seed in 841 842; do
  gpu=$((seed - 841))
  CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.train_byte_attention --output "$out/run$seed" --precision bf16 --seed "$seed" &
  CUDA_VISIBLE_DEVICES=$((1 - gpu)) python -m benchmarks.train_byte_attention --output "$out/run$seed" --precision mx --seed "$seed" &
  wait
done
python -m benchmarks.report_byte_attention "$out/run841" "$out/run842"
python -m pytest -q tests/test_byte_attention.py
```

The original local files are under `research_data/byte_attention_198d1b1/run{841,842}/{bidi,causal,causal_gqa}/{bf16,mx}/`. Each folder contains `config.json`, per-step `metrics.jsonl` and a `last.pt` checkpoint with model and optimizer state. The large checkpoint files are ignored by Git.
