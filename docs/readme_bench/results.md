# Per-shape results

[Method and reproduction](README.md) · [Raw measurements](measurements.json) · [Tuning decisions](tuning.json.gz)

| RTX layer | Shapes | Train forward | Backward | Forward + backward | Inference | Packed-weight inference |
|---|---:|---:|---:|---:|---:|---:|
| MXFP8 linear | 4 | 2.35× | 1.96× | 2.10× | 2.35× | 1.57× |
| NVFP4 linear | 4 | 3.39× | 2.00× | 2.30× | 3.36× | 1.79× |
| MXFP8 SwiGLU | 3 | 2.09× | 1.14× | 1.32× | 2.39× | — |
| NVFP4 SiTU GLU | 3 | 1.66× | 1.28× | 1.37× | 1.84× | — |
| MXFP8 BalancedMoE | 3 | 1.13× | 0.86× | 0.96× | 1.16× | — |
| NVFP4 BalancedMoE | 3 | 1.13× | 1.15× | 1.13× | 1.14× | — |
| MXFP8 attention | 8 | 1.78× | 1.65× | 1.69× | 2.25× | — |

## Speedups over BF16

Dimensions are tokens × model width → output width for linear layers or → gated hidden width for MLPs and experts. Attention lists query/KV heads and head width. The per-shape linear rows below use packed weights for inference. The next table compares both weight modes. The last column identifies the inference backend for attention.

| Case | Format | Workload | Train forward | Backward | F+B | Inference | Backend |
|---|---|---|---:|---:|---:|---:|---|
| out | mxfp8 | 4,096 × 1024 → 1024 | 2.26× | 1.81× | 1.97× | 1.43× | — |
| out | nvfp4 | 4,096 × 1024 → 1024 | 2.50× | 1.88× | 2.02× | 1.15× | — |
| qkv | mxfp8 | 8,192 × 1024 → 3072 | 2.60× | 1.85× | 2.08× | 1.78× | — |
| qkv | nvfp4 | 8,192 × 1024 → 3072 | 4.24× | 1.87× | 2.30× | 2.15× | — |
| wide | mxfp8 | 16,384 × 2048 → 2048 | 2.32× | 2.09× | 2.18× | 1.59× | — |
| wide | nvfp4 | 16,384 × 2048 → 2048 | 3.81× | 2.09× | 2.47× | 1.95× | — |
| down | mxfp8 | 8,192 × 4096 → 1536 | 2.26× | 2.13× | 2.18× | 1.50× | — |
| down | nvfp4 | 8,192 × 4096 → 1536 | 3.26× | 2.18× | 2.45× | 2.14× | — |
| mlp768 | mxfp8 | 4,096 × 768 → 2048 | 1.49× | 1.01× | 1.10× | 2.18× | — |
| mlp768 | nvfp4 | 4,096 × 768 → 2048 | 1.22× | 1.20× | 1.19× | 1.40× | — |
| mlp1024 | mxfp8 | 8,192 × 1024 → 2816 | 2.46× | 1.25× | 1.46× | 2.51× | — |
| mlp1024 | nvfp4 | 8,192 × 1024 → 2816 | 1.77× | 1.25× | 1.38× | 1.94× | — |
| mlp1536 | mxfp8 | 16,384 × 1536 → 4096 | 2.49× | 1.18× | 1.43× | 2.51× | — |
| mlp1536 | nvfp4 | 16,384 × 1536 → 4096 | 2.11× | 1.38× | 1.56× | 2.30× | — |
| e32 | mxfp8 | 4,096 × 512 → 128 · E32 top-4 · shared 512 | 0.82× | 0.79× | 0.80× | 0.97× | — |
| e32 | nvfp4 | 4,096 × 512 → 128 · E32 top-4 · shared 512 | 0.85× | 1.00× | 0.90× | 0.96× | — |
| e60 | mxfp8 | 30,720 × 768 → 256 · E60 top-4 · shared 768 | 1.40× | 0.88× | 1.04× | 1.28× | — |
| e60 | nvfp4 | 30,720 × 768 → 256 · E60 top-4 · shared 768 | 1.36× | 1.23× | 1.28× | 1.22× | — |
| e100 | mxfp8 | 25,600 × 1024 → 256 · E100 top-4 · shared 1024 | 1.26× | 0.92× | 1.05× | 1.26× | — |
| e100 | nvfp4 | 25,600 × 1024 → 256 · E100 top-4 · shared 1024 | 1.26× | 1.24× | 1.25× | 1.24× | — |
| short | mxfp8 | 4 × 512 · 8/8 heads · D64 · bidi | 1.11× | 1.49× | 1.38× | 1.47× | CuTe |
| encoder | mxfp8 | 4 × 2048 · 8/8 heads · D64 · bidi | 1.79× | 1.68× | 1.71× | 2.20× | CuTe |
| long | mxfp8 | 2 × 4096 · 8/8 heads · D64 · bidi | 1.91× | 1.70× | 1.75× | 2.31× | CuTe |
| images | mxfp8 | 16 packed, 16,432 tokens · 8/8 heads · D64 · bidi | 1.85× | 1.59× | 1.65× | 2.23× | CuTe |
| vision128 | mxfp8 | 8 packed, 7,600 tokens · 8/8 heads · D128 · bidi | 2.03× | 1.73× | 1.81× | 2.18× | CuTe |
| causal | mxfp8 | 4 × 2048 · 8/8 heads · D64 · causal | 1.82× | 1.87× | 1.85× | 2.45× | CuTe |
| gqa64 | mxfp8 | 16 packed, 16,368 tokens · 8/2 heads · D64 · causal | 1.77× | 1.61× | 1.64× | 2.53× | CuTe |
| gqa128 | mxfp8 | 4 × 2048 · 8/2 heads · D128 · causal | 2.20× | 1.59× | 1.74× | 2.93× | CuTe |

## Linear inference with and without offline packing

Both columns use the same BF16 control definition. The dynamic run repeats training as a consistency check. Only its no-grad inference column appears here. [Dynamic run samples](dynamic.json)

| Shape | Format | Packed weight | Dynamic weight |
|---|---|---:|---:|
| out | mxfp8 | 1.43× | 2.27× |
| out | nvfp4 | 1.15× | 2.51× |
| qkv | mxfp8 | 1.78× | 2.56× |
| qkv | nvfp4 | 2.15× | 4.20× |
| wide | mxfp8 | 1.59× | 2.34× |
| wide | nvfp4 | 1.95× | 3.81× |
| down | mxfp8 | 1.50× | 2.25× |
| down | nvfp4 | 2.14× | 3.19× |

## Median microseconds

Each cell gives BF16 / RTX across 16 observations per arm. The paired estimator above uses within-group ratios, so dividing these pooled medians can give a slightly different value.

| Case | Format | Train forward | Backward | F+B | Inference |
|---|---|---:|---:|---:|---:|
| out | mxfp8 | 47.4 / 21.0 | 96.3 / 53.2 | 140.5 / 71.5 | 47.0 / 33.1 |
| out | nvfp4 | 47.2 / 18.8 | 96.3 / 51.2 | 139.6 / 69.0 | 47.0 / 40.9 |
| qkv | mxfp8 | 232.4 / 89.5 | 499.7 / 270.3 | 732.7 / 353.0 | 231.7 / 130.0 |
| qkv | nvfp4 | 232.0 / 54.6 | 499.7 / 267.3 | 732.9 / 317.9 | 231.7 / 107.8 |
| wide | mxfp8 | 608.7 / 262.3 | 1228.8 / 590.3 | 1834.8 / 842.2 | 607.7 / 381.4 |
| wide | nvfp4 | 608.8 / 160.5 | 1228.8 / 588.8 | 1835.3 / 743.8 | 607.5 / 312.2 |
| down | mxfp8 | 480.6 / 213.1 | 906.2 / 426.0 | 1386.3 / 637.1 | 478.8 / 319.8 |
| down | nvfp4 | 480.5 / 147.3 | 906.2 / 415.8 | 1385.4 / 565.2 | 479.0 / 223.5 |
| mlp768 | mxfp8 | 190.8 / 128.2 | 417.8 / 413.7 | 599.7 / 543.0 | 188.7 / 87.0 |
| mlp768 | nvfp4 | 192.8 / 158.2 | 405.5 / 337.9 | 592.5 / 497.2 | 192.8 / 137.8 |
| mlp1024 | mxfp8 | 679.7 / 275.2 | 1438.7 / 1156.6 | 2117.7 / 1459.5 | 678.7 / 268.9 |
| mlp1024 | nvfp4 | 683.4 / 387.4 | 1430.5 / 1144.8 | 2115.9 / 1543.5 | 678.7 / 352.2 |
| mlp1536 | mxfp8 | 2908.2 / 1162.1 | 5802.0 / 4892.7 | 8708.0 / 6045.4 | 2895.1 / 1152.6 |
| mlp1536 | nvfp4 | 2874.2 / 1369.9 | 5779.5 / 4186.1 | 8714.3 / 5579.7 | 2894.3 / 1254.3 |
| e32 | mxfp8 | 295.7 / 361.1 | 268.3 / 342.0 | 565.8 / 707.9 | 274.0 / 282.0 |
| e32 | nvfp4 | 298.2 / 349.7 | 264.8 / 264.2 | 561.0 / 620.4 | 275.2 / 285.8 |
| e60 | mxfp8 | 2486.5 / 1780.5 | 3552.2 / 4038.8 | 6026.0 / 5806.1 | 2177.8 / 1694.4 |
| e60 | nvfp4 | 2487.3 / 1819.2 | 3548.7 / 2893.0 | 6021.3 / 4699.9 | 2177.3 / 1783.0 |
| e100 | mxfp8 | 3949.5 / 3139.3 | 4401.1 / 4808.9 | 8344.7 / 7964.6 | 2685.3 / 2136.4 |
| e100 | nvfp4 | 3945.0 / 3135.8 | 4403.1 / 3545.2 | 8333.7 / 6689.8 | 2689.4 / 2160.5 |
| short | mxfp8 | 18.3 / 16.5 | 42.7 / 28.7 | 59.9 / 43.3 | 18.4 / 12.6 |
| encoder | mxfp8 | 204.0 / 113.4 | 515.8 / 307.2 | 720.9 / 421.5 | 204.1 / 92.8 |
| long | mxfp8 | 402.6 / 211.6 | 1007.3 / 589.8 | 1412.3 / 804.4 | 403.4 / 174.4 |
| images | mxfp8 | 304.6 / 164.2 | 724.7 / 454.6 | 1032.3 / 624.1 | 304.5 / 136.2 |
| vision128 | mxfp8 | 286.4 / 141.1 | 657.1 / 378.9 | 948.3 / 524.0 | 286.7 / 131.4 |
| causal | mxfp8 | 138.0 / 75.8 | 298.7 / 159.7 | 436.4 / 235.8 | 136.8 / 55.6 |
| gqa64 | mxfp8 | 196.9 / 110.8 | 487.1 / 303.1 | 689.3 / 419.5 | 195.7 / 77.3 |
| gqa128 | mxfp8 | 252.6 / 115.1 | 534.8 / 335.8 | 793.3 / 454.8 | 252.4 / 86.3 |

## Relative L2 differences from BF16

Each value is the norm of the difference divided by the reference norm. Input means dX for layers and dQ for attention. The maximum covers all individual gradients, including scalar router parameters. A small reference gradient can produce a large relative difference. These are synthetic inputs and random upstream gradients.

| Case | Format | Training output | Input gradient | Largest gradient difference | Inference output |
|---|---|---:|---:|---:|---:|
| out | mxfp8 | 3.57% | 3.58% | 3.78% (weight) | 3.57% |
| out | nvfp4 | 13.90% | 3.58% | 3.78% (weight) | 13.93% |
| qkv | mxfp8 | 3.57% | 3.57% | 3.78% (weight) | 3.57% |
| qkv | nvfp4 | 13.91% | 3.57% | 3.78% (weight) | 13.94% |
| wide | mxfp8 | 3.82% | 3.82% | 3.82% (input) | 3.82% |
| wide | nvfp4 | 13.91% | 3.82% | 3.82% (input) | 13.94% |
| down | mxfp8 | 3.57% | 3.57% | 3.78% (weight) | 3.57% |
| down | nvfp4 | 13.91% | 3.57% | 3.78% (weight) | 13.95% |
| mlp768 | mxfp8 | 6.61% | 6.68% | 6.68% (input) | 6.61% |
| mlp768 | nvfp4 | 23.65% | 15.26% | 19.80% (down) | 23.65% |
| mlp1024 | mxfp8 | 6.61% | 6.70% | 6.70% (input) | 6.61% |
| mlp1024 | nvfp4 | 23.67% | 15.38% | 19.82% (down) | 23.67% |
| mlp1536 | mxfp8 | 6.62% | 6.73% | 6.73% (input) | 6.62% |
| mlp1536 | nvfp4 | 23.69% | 15.58% | 19.86% (down) | 23.69% |
| e32 | mxfp8 | 6.60% | 6.64% | 25.37% (router bias) | 6.60% |
| e32 | nvfp4 | 8.58% | 7.44% | 126.28% (router logit scale) | 8.58% |
| e60 | mxfp8 | 6.60% | 6.67% | 6.79% (expert weight) | 6.60% |
| e60 | nvfp4 | 9.11% | 7.70% | 130.24% (router logit scale) | 9.11% |
| e100 | mxfp8 | 6.61% | 6.70% | 307.34% (router logit scale) | 6.61% |
| e100 | nvfp4 | 8.59% | 7.50% | 491.12% (router logit scale) | 8.59% |
| short | mxfp8 | 5.30% | 6.77% | 6.77% (Q) | 5.30% |
| encoder | mxfp8 | 5.36% | 6.85% | 6.85% (Q) | 5.36% |
| long | mxfp8 | 5.43% | 6.85% | 6.85% (Q) | 5.43% |
| images | mxfp8 | 5.37% | 6.79% | 6.79% (Q) | 5.37% |
| vision128 | mxfp8 | 5.23% | 6.61% | 6.61% (Q) | 5.23% |
| causal | mxfp8 | 4.83% | 6.57% | 6.57% (Q) | 4.83% |
| gqa64 | mxfp8 | 4.72% | 6.53% | 6.53% (Q) | 4.72% |
| gqa128 | mxfp8 | 4.79% | 6.44% | 6.44% (Q) | 4.79% |

## Tuning coverage

A search can serve multiple rows. Attention counts the default schedule and recorded challengers. Other entries count attempted trials from the persistent tuning records. A search can stop early or reject a candidate.

| Component | Searches | Attempts per search |
|---|---:|---|
| `balanced_router_affinity` | 3 | 3 × 2 |
| `balanced_routing` | 6 | 6 × 32 |
| `flash_attention_inference` | 8 | 1 × 3, 5 × 4, 2 × 5 |
| `mxfp8_balanced_experts` | 6 | 6 × 32 |
| `mxfp8_bwd` | 4 | 4 × 32 |
| `mxfp8_cute_panels` | 8 | 8 × 64 |
| `mxfp8_prequant_fwd` | 4 | 4 × 32 |
| `mxfp8_recompute_mlp` | 12 | 12 × 32 |
| `mxfp8_weight_prequant_fwd` | 4 | 4 × 32 |
| `nvfp4_expert_training` | 3 | 3 × 3 |
| `nvfp4_jit_row_region_fwd` | 4 | 4 × 32 |
| `nvfp4_recompute_mlp` | 6 | 6 × 32 |
| `nvfp4_weight_prequant_fwd` | 4 | 4 × 32 |
