# Frozen TinyLlama with RTX MXFP8 attention

This study evaluates the original square-scaled training kernel on frozen weights. See the [public forward-only path](../attention_inference/README.md) for per-row Q/K scales, BF16 cached appends and encoder comparisons.

Switching all 22 layers to MXFP8 for inference raised WikiText-2 perplexity by **0.61%** relative to PyTorch FlashAttention. Accuracy fell by **0.104 percentage points**. For this checkpoint, quantizing Q and K accounts for nearly all the observed increase in loss.

## Full test split

| Attention | Perplexity ↓ | Top-1 accuracy | Same top choice as FA2 | Mean KL from FA2, nats |
|---|---:|---:|---:|---:|
| PyTorch FA2, BF16 | 7.77047 | 55.940% | 100% | 0 |
| Upstream FA4, BF16 | 7.76981 | 55.932% | 99.058% | 0.00036 |
| RTX FA, BF16 | 7.76981 | 55.932% | 99.058% | 0.00036 |
| RTX MXFP8 Q/K with BF16 PV | 7.81664 | 55.857% | 95.952% | 0.00684 |
| RTX MXFP8 Q/K and PV | 7.81779 | 55.837% | 95.875% | 0.00726 |

[Full scores](full.json) cover 341,468 next-token predictions in 167 contiguous windows, including the partial final window. Each window uses up to 2,048 input tokens and predicts the following token at every position, including its final position. Context resets between windows. We joined all test rows with two newlines and used the checkpoint tokenizer once with one initial BOS. Tokenization, context resets and target selection matter when comparing perplexity to other reports.

The 95% paired bootstrap interval for relative perplexity change was +0.56% to +0.66% versus FA2. In the [Q/K ablation](qk.json), BF16 PV with the same square-packed Q/K accounted for 0.00592 of the 0.00607 extra nats per target. Switching PV to MXFP8 added another 0.00015 nats, with a paired interval from −0.00036 to +0.00067. That increment is too small to resolve here. The Q/K run uses the RTX packed TMA path with BF16 V. The two kernels can differ in rounding and tile handling. FA2 and full MX were repeated in both runs and yielded identical aggregate scores across runs.

## Cached decoding

| Attention | Perplexity ↓ | Top-1 accuracy | Same top choice as FA2 |
|---|---:|---:|---:|
| PyTorch FA2 | 6.69210 | 58.203% | 100% |
| Upstream FA4 | 6.68530 | 58.464% | 98.991% |
| RTX BF16 | 6.68530 | 58.464% | 98.991% |
| RTX MXFP8 | 6.72697 | 58.301% | 95.996% |

[Cached scores](decode.json) cover 48 prompts evenly spaced over the test split with initial lengths cycling through 255, 1,023 and 1,983 tokens. Each step appends one true token to the cache and scores the next. All backends saw identical prefixes for 3,072 predictions. The relative perplexity difference was +0.52%, with a 95% interval from −0.01% to +1.05%. This smaller sample measures incremental prediction. It cannot establish long-form generation quality. Intervals throughout resample paired windows or prompts 5,000 times with seed 841 and condition on this single trained model.

The benchmark retains Hugging Face's BF16 dynamic cache. The MX path also keeps packed K and V per layer. An append refreshes at most the last 32 positions from cached BF16 values. Completed tiles are reused, with no recomputation of earlier transformer states. We verified the packed cache against full-prefix encoding byte for byte as lengths grew from 61 to 131. This setup tests arithmetic and cache updates and provides no evidence of KV memory savings. The Q/K scales in a full forward can depend on later rows in a square. Cached scoring uses only the available prefix.

## Full-model latency

**Keep BF16 FlashAttention for token-by-token serving.** MXFP8 produced a modest speedup for 2,048-token prompts, lost that advantage at 512 tokens, and took 43% longer per cached step than FA2. At 2,048 tokens, switching from upstream FA4 to MXFP8 saved about 0.33 ms per single prompt.

| Phase | Batch | Tokens | FA2 ms | FA4 ms | RTX BF16 ms | RTX MX ms | MX vs FA2 | MX vs FA4 | MX vs RTX BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prompt | 1 | 512 | 7.925 | 7.837 | 7.832 | 7.955 | 0.999× | 0.985× | 0.987× |
| Prompt | 1 | 2,048 | 26.432 | 25.452 | 25.463 | 25.120 | 1.054× | 1.013× | 1.014× |
| Prompt | 4 | 2,048 | 101.869 | 100.278 | 100.283 | 98.452 | 1.035× | 1.019× | 1.018× |
| Single append | 1 | 1,983 + 1 | 2.552 | 2.981 | 2.979 | 3.649 | 0.699× | 0.817× | 0.817× |

[Timing samples](time.json) were collected on an otherwise idle 5090. Each baseline A ran against MX B in four blocks ordered `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB`, with a four-second gap between blocks and equal warmup. Each sample averages 8 graph replays for a single prompt, 4 at batch four or 32 for decode. Ratios are the median of four within-block ratios of median latency. The MX latency column uses the pairing with FA4. Every replay was for the full model with the last token's logits. We checked captured output against eager output before timing.

Prompt timing includes packing and uses no persistent cache. The cached case repeats one append to a fixed prefix and includes the HF dynamic cache update plus MX tail packing where applicable. It excludes prompt processing, tokenization, sampling and host scheduling. The RTX kernel uses a 64-row query tile even when there is only one query. This and maintaining the extra MX buffers make the result specific to this adapter. A dedicated compressed KV decoder would require a separate measurement.

## Setup

- [TinyLlama 1.1B base](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/tree/59f6f375b26bde864a6ca194a9a3044570490064) has 1,100,048,384 parameters, 32 query and four KV heads of width 64. The [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) and weights were verified against their published SHA-256 digests.
- All runs loaded identical frozen weights into BF16. Transformers retained its native embeddings, RoPE, projections, normalization and language model head. The attention hook operates on the rotated queries and keys. It adds no Q/K normalization. The FA2 hook reproduced native Hugging Face SDPA logits exactly on a 257-token prompt with FlashAttention forced.
- Full MX uses the private RTX packed kernel for both QK and PV, square 32×32 E4M3 blocks with power-of-two scales for Q/K/V, and an FP32 softmax denominator. Output activations return to BF16. The benchmark uses the existing low-level forward directly for the 32:4 layout. The experiment does not extend the public training API.
- HOME RTX 5090, Torch 2.14.1+cu132, Triton 3.8.0, Transformers 5.20.2. Quality scoring shared a card with a training run. The RTX source was isolated from local experiments at commit `198d1b1`. The upstream FA4 loader verifies the pinned CuTe source digest. The full and decode JSON record the scoring script before the Q/K control and timing mode were added.

## Reproduce

Use a clean checkout of the RTX source above with the benchmark scripts and the pinned [upstream FA4 tree](https://github.com/Dao-AILab/flash-attention/tree/064643897f27c3d7b2058743d9e4dbdbf0d66325) in `FA4`. Only the safetensors, config, tokenizer and test data are needed. The script checks all four digests and loads from local files.

```bash
folder=training_data/byte150/tinyllama
mkdir -p "$folder"
model=TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T
pin=59f6f375b26bde864a6ca194a9a3044570490064
for file in model.safetensors config.json tokenizer.json; do
  curl -fLsS "https://huggingface.co/$model/resolve/$pin/$file" -o "$folder/$file"
done
wiki=b08601e04326c79dfdd32d625aee71d232d685c3
curl -fLsS "https://huggingface.co/datasets/Salesforce/wikitext/resolve/$wiki/wikitext-2-raw-v1/test-00000-of-00001.parquet" -o "$folder/test.parquet"
for mode in quality decode time; do
  python -m benchmarks.evaluate_tinyllama_attention "$folder" --fa4-source "$FA4" \
    --mode "$mode" --output "$mode.json"
done
python -m benchmarks.evaluate_tinyllama_attention "$folder" --backends fa2 qk mx --output qk.json
```
