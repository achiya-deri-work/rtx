# Wide 20M packed byte models

[Explore validation curves](curves.html) · [Final results](comparison.md) · [Per-seed metrics](comparison.json) · [Causal context analysis](slices.md)

The test compares training with BF16 Torch FA2, the RTX MXFP8 Triton control, CuTe MXFP8 and CuTe MXFP8 with K gain. Every variant includes QK RMSNorm, RoPE and learned scaling. Each uses the same BF16 projections and gated GELU MLP. The MXFP8 paths call the experimental attention implementation directly.

| Model | Parameters | Layers | Width | Q heads | KV heads | Head dim | FFN width |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bidirectional and causal MHA | 20,652,832 | 4 | 768 | 8 | 8 | 64 | 1,536 |
| Causal GQA | 19,866,912 | 4 | 768 | 8 | 2 | 128 | 1,280 |

Each run processes 2,048 updates × 16,384 input tokens from packed FineWeb-Edu. Maximum segment length is 2,048. The bidirectional model targets 30% of eligible bytes until the last 409 steps, then 15%. Validation uses 78,826 truly masked bytes. The causal models predict 523,985 next-byte targets. No target crosses a packed segment boundary. All policies see the same fixed validation windows. Both initial weights and training order change with seed.

AdamW uses FP32 weights and moments, betas 0.9 and 0.95, 0.1 decay on matrices, gradient clipping at 1 and peak learning rate 0.0004. Warmup takes 128 steps. Cosine decay to 10% occupies the final 409 steps.

## Results

On two RTX 5090s, CuTe without gain had the highest measured step throughput in all three tasks. The training calls used fixed native schedules. These timings include the model around attention and use FP32 embeddings, residual streams and layer norms with BF16 linear and attention boundaries. The study isolates attention under this recipe.

| Task | FA2 bits | Triton bits | CuTe bits | CuTe + K gain bits | CuTe speed vs FA2 |
|---|---:|---:|---:|---:|---:|
| Masked MHA64 | 1.07378 | 1.07777 | 1.07531 | 1.07684 | 1.075× |
| Causal MHA64 | 1.94257 | 1.94065 | 1.83300 | 1.91963 | 1.049× |
| Causal GQA128 | 1.96561 | 1.96528 | 1.96713 | 1.96745 | 1.106× |

CuTe's final causal MHA64 loss was lower by 0.11104 and 0.10811 bits per target on seeds 923 and 927. The difference persisted on 523,976 additional targets with both checkpoints evaluated in FA2. In that post-hoc analysis, the CuTe-trained models scored 0.6991 vs 1.2375 bits for repeated four-byte contexts with the same next byte, and 3.4465 vs 3.3744 when the next byte changed. This observation leaves the cause and duration of the advantage open. The other two tasks showed small mean differences, and the bidirectional comparison changed sign between seeds.

## Reading the results

Native scores use the attention backend used for training. The shared FA2 evaluation switches each trained checkpoint to BF16 attention without changing its weights. Comparing these two scores for the same weights measures the effect of the evaluation backend. Comparing different checkpoints under shared FA2 measures the difference that persists in the learned models.

Each seed ran on one RTX 5090 with four independent models interleaved through all 24 orders. Each measured step includes a CUDA graph replay for forward and backward, gradient clipping and an AdamW update. Ratios use the median of paired FA2 time divided by variant time across the last 2,016 updates, then average over seeds. Input staging and validation are outside the measured interval. Absolute times can vary between cards.

Two seeds and 33.55M input tokens per run make this an early learning check. These results cannot establish equivalence or predict long training.

## Reproduction

The measurements used RTX revision 0fbbf83 with these benchmark scripts, PyTorch 2.14.1+cu132 and CuTe DSL 4.7.0. Run from the repository root with the original corpus at training_data/byte150/fineweb.npy. The compressed task records contain corpus, script, initial weight and data-stream digests along with per-step loss, preclip gradient norm and milliseconds. Set TR to a new output directory.

```bash
export TR=/path/to/new/output
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_cute_byte "$TR" --seed 923 --tasks bidi causal causal_gqa &
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_cute_byte "$TR" --seed 927 --tasks causal_gqa bidi causal &
wait
python -m benchmarks.report_cute_byte "$TR" --seeds 923 927
python -m benchmarks.slice_cute_byte "$TR"
```

[Bidirectional records](bidi.json.gz) · [Causal records](causal.json.gz) · [GQA records](causal_gqa.json.gz) · [Context counts and scores](causal-slices.json)
