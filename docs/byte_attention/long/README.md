# Scaling byte-level attention training on TinyStories

The 18-layer causal MHA decoder finished within **0.00023 bits per target** across precisions on the original validation split. The earlier six-layer gap was 0.00537 bits in favor of BF16. The earlier difference did not grow with this larger training budget.

## Original validation split

Each row averages two seeds. Lower loss is better. BF16 and MXFP8 label the attention arithmetic during training and evaluation. All other layers have the same precision in each pair. The last column compares MXFP8-trained and BF16-trained weights with both evaluated in BF16. A positive delta means the MXFP8-trained model had higher loss.

| Model | Parameters | BF16 bits | MXFP8 bits | BF16 accuracy | MXFP8 accuracy | Δ bits scored in BF16 |
|---|---:|---:|---:|---:|---:|---:|
| Bidirectional MHA | 40,261,520 | 0.10313 | 0.10167 | 97.76% | 97.83% | −0.00159 |
| Causal MHA | 40,261,520 | 0.71058 | 0.71081 | 84.15% | 84.12% | −0.00004 |
| Causal GQA | 33,183,632 | 0.70963 | 0.70835 | 84.20% | 84.22% | −0.00165 |

![Two-seed validation loss and paired differences](learning.png)

The encoder predicts 39,300 hidden bytes using both directions. The decoders predict 261,768 next symbols, including end-of-story separators. Loss across these objectives is not directly comparable. On this split MXFP8 loss fell 72.3%, 22.0% and 23.1% respectively relative to the [six-layer study](../README.md). Depth, training duration and the schedule in absolute steps all changed together, so the comparison cannot isolate their individual effects.

## Training and validation

- Initialized twelve fresh models with seeds 841 and 842. Tripled depth from six to eighteen and increased the optimizer budget from 2,048 to 8,192 steps. Each model saw 134,217,728 input positions from disjoint 16,384-position windows. The same two seed-specific permutations extend the earlier data streams.
- Kept width 512, gated GELU width 768, eight D64 query heads and either eight or two KV heads. All layers have global attention within each packed segment. RoPE restarts at boundaries and uses 1,024 positions at most. The larger corpus sample used 18–33 segments per step across the two seeds. The encoder masking rate drops from 30% to 15% at step 6,555. Validation always uses fixed 15% hidden targets.
- Used the existing FP32 AdamW recipe, peak learning rate 0.0004, 512 warmup steps and 1,638 cosine decay steps. CUDA graphs replay forward and backward. Model weights, optimizer state and dQ accumulation remain FP32. Only the attention path changes between ordinary BF16 and the private MXFP8 schedule 8.
- The [paired report](summary.json) checks per-pair initialization, token, target, position and offset hashes. The training script, token cache and runtime versions match the earlier study. The 18-layer study used a clean source archive of `198d1b1` with the training harness added. HOME RTX 5090 GPU 0 ran BF16 for seed 841 and MXFP8 for seed 842. GPU 1 ran the reverse. Training elapsed times are unsuitable for speedup claims.

## Independent check with a common BF16 scorer

We reloaded all 24 small and large checkpoints, checked finite FP32 parameters and optimizer moments at the expected step, and scored each using BF16 attention. This removes evaluation quantization from the comparison. In particular, future tokens cannot affect the causal scores through a shared square scale in this evaluation.

The [reserved set](holdout.json) contains 128 new windows with 2,097,152 input positions. The sampler excluded every training window from either seed and both original validation splits. Each selected window has unused neighbors with story boundaries on both sides. This prevents overlap by story position. Repeated or similar text elsewhere in TinyStories may still occur. There are 314,300 hidden-byte targets and 2,094,166 causal targets.

| Task | 6 layers BF16 | 6 layers MX | 18 layers BF16 | 18 layers MX | 18-layer Δ seed 841 | 18-layer Δ seed 842 |
|---|---:|---:|---:|---:|---:|---:|
| Masked bytes | 0.34537 | 0.34448 | 0.10269 | 0.10185 | −0.00029 | −0.00139 |
| Next symbol MHA | 0.86702 | 0.87238 | 0.65175 | 0.65105 | −0.00033 | −0.00107 |
| Next symbol GQA | 0.88964 | 0.87986 | 0.65076 | 0.64967 | −0.00200 | −0.00017 |

On these windows the smaller causal MHA models reproduced the earlier +0.00536-bit MXFP8 deficit. At 18 layers the difference was −0.00070. The two training precisions gave essentially identical causal MHA accuracy, 85.37%. The largest mean absolute loss gap among the larger models was 0.00109 bits. The individual-window bootstrap intervals in the JSON condition on the trained models. They measure sampling uncertainty over this text and cannot quantify variation across training seeds. Two seeds on one dataset support practical parity in this experiment, with no evidence of a systematic accuracy advantage or a claim about larger-scale pretraining.

## Reproduce

From the repo root with the same TinyStories token cache as the smaller run, use a fresh output path. The trainer creates new task directories and refuses to replace existing ones. Keep both smaller runs available for the additional holdout check.

```bash
small=research_data/byte_attention_198d1b1
large=research_data/byte_attention_replication18
for seed in 841 842; do
  gpu=$((seed - 841))
  for mode in bf16 mx; do
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.train_byte_attention \
      --output "$large/run$seed" --precision "$mode" --seed "$seed" \
      --layers 18 --steps 8192 --interval 512 --tasks causal bidi causal_gqa &
    gpu=$((1 - gpu))
  done
  wait
done
python -m benchmarks.report_byte_attention "$large/run841" "$large/run842" > "$large/summary.json"
python -m benchmarks.evaluate_byte_attention "$small/run841" "$small/run842" \
  "$large/run841" "$large/run842" --output "$large/holdout.json"
python -m pytest -q tests/test_byte_attention.py
```

The original local training directories are under `research_data/byte_attention_198d1b1/long18/run{841,842}/{bidi,causal,causal_gqa}/{bf16,mx}/`. Each contains `last.pt` (model and optimizer), per-step `metrics.jsonl`, and `config.json`. The 12 large checkpoints occupy about 5.2 GiB and are ignored by Git. Run `python docs/byte_attention/long/plot.py` with Matplotlib to regenerate the figure from the two summary files.
