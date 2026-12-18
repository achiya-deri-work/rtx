# Projected MXFP8 cross-attention on RTX 5090

18 December 2026 · local RTX 5090 · Torch 2.14.1+cu132 · SM120 · [raw timings and relative L2](cross_attention.json.gz)

## Matched self-attention and cross-attention

In the 16 matched comparisons, CA achieved 95.6–100.1% of SA throughput.
Forward results matched exactly. The largest relative L2 difference across
compared gradients was 0.41%. The largest time gap was in bidirectional
MHA128. With unequal lengths, separate KV was faster for image queries
and combined KV won for the causal GQA128 case.

SA and CA share weights, token values, positions and incoming gradient.
CA uses independent query and memory allocations. Results include all four
projections, per-head RMSNorm, split-half RoPE, query gain, square attention
and their requested gradients. No residual or checkpointing. O is the
internal attention result. Both modules return BF16.

Each pack has 16,384 tokens per side. Images use 16 slots of 256–2,304
tokens, uniform uses 16 × 1,024, and text uses eight slots of 512–4,096.
The model width is eight times the head dimension. GQA has two KV heads.
Both arms independently warm the same bounded search with a fresh cache,
up to eight plans, a 90 second cap and two calls per tuning sample.
Forward uses no grad. Training measures forward and backward together.

Times are median warm CUDA graph replay milliseconds over 16 observations
per arm. Ratios are the reciprocal of the median of four within-block CA/SA
time ratios. The benchmark uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with
four seconds between blocks. A ratio above one favors CA. Separate runs on
different cards measured the two O storage modes. Compare within a row.

| Pack | O | SA fwd | CA fwd | Ratio | SA train | CA train | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| Packed images bidi MHA64 | bf16 | 0.3219 | 0.3268 | 0.986× | 1.1772 | 1.2086 | 0.974× |
| Uniform bidi MHA64 | bf16 | 0.2943 | 0.2976 | 0.991× | 1.0277 | 1.0346 | 0.995× |
| Packed text causal GQA128 | bf16 | 0.6677 | 0.6759 | 0.985× | 2.4811 | 2.5291 | 0.982× |
| Packed images bidi MHA128 | bf16 | 0.9503 | 0.9903 | 0.961× | 3.1722 | 3.3169 | 0.956× |
| Packed images bidi MHA64 | mxfp8 | 0.3157 | 0.3177 | 0.995× | 1.4013 | 1.4409 | 0.973× |
| Uniform bidi MHA64 | mxfp8 | 0.2845 | 0.2873 | 0.990× | 1.2453 | 1.2460 | 1.001× |
| Packed text causal GQA128 | mxfp8 | 0.6146 | 0.6261 | 0.982× | 2.7566 | 2.8089 | 0.981× |
| Packed images bidi MHA128 | mxfp8 | 0.9079 | 0.9484 | 0.957× | 3.4785 | 3.6341 | 0.959× |

SA can combine all three projections and compute one input gradient. CA
still needs two independent input gradients. For the numerical comparison
only, sum these gradients in FP32 outside the timing loop. The raw matched
error order is output, summed input gradient, Q/K affine, log gain, and
Q, K, V and output weight gradients.

## Unequal streams

For the image pack use 300 queries per slot and for text use 256. The
memory lengths stay as above. Both arms use CA with native MXFP8 O. Each
arm tunes the attention schedule independently with the projection mode
pinned. Ratios above one favor combined KV. The raw gradient list now
has separate query and memory entries.

| Pack | O | Separate fwd | Combined fwd | Ratio | Separate train | Combined train | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| Packed images bidi MHA64 | mxfp8 | 0.1803 | 0.1886 | 0.956× | 0.6247 | 0.6303 | 0.990× |
| Packed text causal GQA128 | mxfp8 | 0.2420 | 0.2337 | 1.034× | 0.8340 | 0.7702 | 1.084× |

## Numerical scope

The independent dense reference in [the tests](../../tests/test_mxfp8_cross_attention.py)
uses FP32 projection, normalization, rotation, softmax and output arithmetic,
with gradients returned in the leaf dtypes. On query lengths
`[0,63,129,1,71,34]` and memory lengths `[17,0,33,128,193,11]` across both
masks, both head widths and both head groupings, relative L2 was 3.95–4.68%
for outputs, 6.04–6.40% for query input gradients and 5.17–5.61% for memory
input gradients. Projection weight gradients were within 6.4%.
The eight-element log gain gradient varied from 2.99% to 22.18%, with the
largest difference in bidirectional GQA64.

A separate 32-slot bidirectional check used query lengths
`[32,127,129,300]` and memory lengths `[193,64,257,384]`, each repeated
eight times. Gain errors were 7.18% for GQA64 and 11.49% for MHA64. Both
outputs were within 5.1%. These synthetic checks use BF16 O, seed 998,
query width 512 and memory width 384. They do not establish convergence.

An early GQA128 comparison failed during repeated graph capture with
CUDA error 719. The final tuner captures on its own stream without clearing
the allocator cache between trials. The failure did not recur in the
completed comparisons. The underlying driver fault was not isolated.
A separate Compute Sanitizer memcheck covered twelve combined KV training
cases with uneven packs and all three O modes. It reported zero errors.

## Reproduction

```bash
python -m benchmarks.bench_cross_attention
python -m benchmarks.bench_cross_attention --output-storage mxfp8
python -m benchmarks.bench_cross_attention --asymmetric --output-storage mxfp8
python -m pytest -q tests/test_mxfp8_cross_attention.py
```
