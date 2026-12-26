# Packed inference on trained 82M MoE decoders

[Protocol and reproduction](protocol.md) · [Full latency distributions](times.csv) · [Quality](scores.csv) · [Setup and compile times](startup.csv) · [GPU 0](prefill0.json) · [GPU 1](prefill1.json)

Two trained six-block E32 top-four Muon checkpoints, one per RTX 5090. All arms within a card start with the same trained weights. Each layer includes the balanced router, routed H128 experts and an H768 shared expert. The comparison runs from token IDs to logits, using BF16 attention. The router sees one pool across the input. This study measures batched prefill and does not qualify incremental decoding.

## Latency on the original schedules

Each cell gives GPU 0 / GPU 1. Latencies are medians in milliseconds on captured compiled models. Speedups use the median of four paired group ratios. Values above 1 favor full NVFP4. Each model has 16 samples per pair on each board. A sample averages 16 graph replays.

| Batch × length | NVFP4 | MXFP8 | vs MXFP8 | vs hybrid | vs BF16 |
|---|---:|---:|---:|---:|---:|
| 1 × 128 | 2.560 / 2.265 | 2.312 / 2.125 | 0.902× / 0.938× | 0.962× / 0.861× | 0.936× / 1.015× |
| 1 × 512 | 1.523 / 1.422 | 1.658 / 1.629 | 1.091× / 1.147× | 1.097× / 1.066× | 1.109× / 1.105× |
| 16 × 512 | 6.368 / 6.081 | 7.139 / 6.865 | 1.121× / 1.130× | 1.057× / 1.072× | 1.353× / 1.357× |

The complete MXFP8 comparison changes QKV, O, routed and shared SiTU. The earlier hybrid changes QKV and O only. The MXFP8 bank and shared expert use benchmark-only packing and a six-plan search. BF16 uses the compiled reference implementation. All four layouts reuse the same router weights and semantics. Routing assignments may differ as hidden states change.

## Readout from the same frozen weights

| Hidden linears | Model MiB | Compiled loss | Compiled accuracy |
|---|---:|---:|---:|
| BF16 | 157.00 | 0.915302 | 71.938% |
| MXFP8 | 81.80 | 0.915644 | 71.920% |
| Hybrid | 51.74 | 0.917814 | 71.856% |
| NVFP4 | 45.41 | 0.920013 | 71.767% |

Model storage sums parameters and buffers, excluding transient workspaces and compiler caches. NVFP4 uses 44.5% less persistent model storage than packed MXFP8. Mean validation covers 131,072 held-out targets per checkpoint at 16 × 512. NVFP4 increased loss by 0.00437 against MXFP8. Even though these checkpoints trained with NVFP4, increasing readout precision helped on both. The checkpoints differ from the 16-block dense training study and cannot establish how its weights would respond.

The archived eager fingerprints matched on both cards for NVFP4 and the hybrid on all shapes. Every packed MXFP8 expert combination matched the dynamic reference with fixed assignments. Fullgraph replay reproduced compiled outputs exactly after changing inputs and after measurement. Compilation changed logits relative to eager by 0.49–3.05% in relative L2. The largest absolute difference in validation loss between eager and compiled was 0.00044.

## Why 128 tokens took longer than 512

[Per-input comparisons](quota.csv) · [Quota kernel traces](quota_kernels.csv) · [GPU 0 replays](quota0.json) · [GPU 1 replays](quota1.json)

At 128 tokens, four routes per token give 512 assignments. The checkpoint recipe uses direct quota selection below 1,024 assignments. A candidate in that kernel can scan all 512 entries to count higher-ranked competitors. The expensive work repeats across repair rounds. At 512 tokens, segmented repair already groups the candidates. The [trace](quota_kernels.csv) showed roughly 16 µs per direct quota call at 128 tokens. Conditional graph counts varied, so the paired event times below determine the actual savings.

Lowering the threshold to 512 switched only the small pool. Each table entry gives GPU 0 / GPU 1. The comparison uses eight inputs per checkpoint and includes the device input copy in both arms. Each latency is the median of per-input medians, in milliseconds. Each speedup is the median of the eight paired ratios.

| Candidate over baseline | Baseline ms | Candidate ms | Speedup | Inputs faster |
|---|---:|---:|---:|---:|
| Segmented over direct, NVFP4 | 2.252 / 2.165 | 1.267 / 1.226 | 1.777× / 1.766× | 8/8 and 8/8 |
| Segmented over direct, MXFP8 | 2.283 / 2.203 | 1.315 / 1.262 | 1.737× / 1.744× | 8/8 and 8/8 |
| NVFP4 over MXFP8, both segmented | 1.316 / 1.264 | 1.265 / 1.222 | 1.023× / 1.035× | 5/8 and 6/8 |

All 32 within-format comparisons returned bitwise identical compiled logits before and after timing. The original input on GPU 0 still favored MXFP8 after changing both routes. The initial single-input result did not establish a general format regression. The much larger win belongs to the quota algorithm and applies to both formats. The routing tuner already supports segmented selection. These checkpoints used an explicit fixed configuration with routing search off. Keep the changed threshold local to this experiment pending broader qualification.
