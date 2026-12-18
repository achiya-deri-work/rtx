# Attention calibration across masks and head layouts

The [tuner](plans.md) works for causal and bidirectional attention at D64 and D128. The [matrix runner](../../benchmarks/attention_plan_matrix.py) exercised 56 distinct workload configurations, then repeated 16 of them after adding two scheduling choices. The [72 raw records](matrix.jsonl.gz) include 22 spaced comparisons of selected plans. A retained default has calibration evidence only.

## Packed results on two RTX 5090s

All ratios compare an RTX tuned plan against the corresponding RTX default. Each pair ran on one GPU. Inputs were synthetic BF16, Torch 2.15.0+cu132, eight query heads, eight or two KV heads, 16 slots and 16,384 tokens. The mixed profile used shuffled image lengths, tail-heavy packs and empty slots at bound 2,048. The spaced comparison used the shuffled pack from that profile. The uniform profile used 16 × 1,024 with an exact bound.

**Default** means no alternative cleared the numerical and timing gates. The table uses the latest run for each workload. The direct BF16 training D64 rows include both forward and backward tile choices and used fullgraph Inductor. Other rows used eager capture. All times measure warm CUDA graph replays.

| Mask and operation | MHA64 | GQA64 | MHA128 | GQA128 |
|---|---:|---:|---:|---:|
| Causal BF16 training | 1.108× | 1.064× | Default | Default |
| Causal BF16 forward | 1.212× | 1.169× | Default | Default |
| Causal MXFP8 inference | 1.167× | 1.172× | 1.082× | 1.103× |
| Causal MXFP8 sublayer forward | 1.039× | 1.047× | 1.028× | 1.038× |
| Causal MXFP8 sublayer training | Default | Default | Default | Default |
| Bidirectional BF16 training | Default | 1.021× | Default | Default |
| Bidirectional BF16 forward | 1.055× | 1.007× | Default | Default |
| Bidirectional MXFP8 inference | Default | Default | Default | Default |
| Bidirectional MXFP8 sublayer forward | Default | Default | Default | Default |
| Bidirectional MXFP8 sublayer training | 1.033× | 1.037× | Default | Default |

Direct attention uses Q, K and V. The sublayer includes input and output projections, Q/K RMSNorm, gain and RoPE. Training includes requested input and parameter gradients. The largest relative L2 against default across all 22 confirmations was below 0.00020. The bidirectional GQA64 BF16 forward result of 1.007× is too small to treat as a reliable gain. The 2% latency threshold applies to the weighted calibration profile.

**Uniform sublayer results** were 1.050× for bidirectional MHA64 and GQA64 training and 1.023× for causal GQA128 training. The other five training and eight forward-only runs kept the default. These uniform measurements predate the causal query-order candidate.

## A separate test on unseen lengths

The [held-out comparisons](heldout.jsonl.gz) calibrated on the same three mixed packs, then timed a fourth pack with lengths `(120, 1928, 911, 1137, 1664, 384, 1493, 555) × 2`. All four used fullgraph Inductor and static shapes. The absolute times are medians in microseconds and the ratios are medians of paired observations. The output and requested gradients matched the default in the recorded numerical checks.

| Causal D64 | Default µs | Selected µs | Speedup | Lowest block |
|---|---:|---:|---:|---:|
| MHA BF16 training | 556.5 | 509.8 | 1.090× | 1.089× |
| GQA BF16 training | 607.5 | 575.8 | 1.056× | 1.052× |
| MHA MXFP8 inference | 91.6 | 78.4 | 1.161× | 1.155× |
| GQA MXFP8 inference | 83.9 | 71.4 | 1.173× | 1.162× |

## What changed

- **Causal forward.** Later queries attend to more keys. A new MXFP8 launch starts with high query indices and spreads those tiles across heads and batches. This shortened the tail for both head widths and both MHA and GQA. For direct causal MXFP8 inference the smallest speedup among the four blocks across all four workloads was 1.078×. The sublayer spends additional time in projections, packing and gradient work. The gain fell to about 1% on the mixed training screens, below the promotion threshold.
- **BF16 training.** The original direct sweep tested one change per candidate. Changing the forward tile to 64×64 produced 1.054× for causal MHA64 and 1.037× for causal GQA64 in eager capture. The later compiled comparison paired it with a 32×128 TMA backward tile. The lowest blocks were 1.103× and 1.060× respectively. Each comparison uses the corresponding default in the same execution mode.
- **Backward grouping.** The sublayer can group one, two or four sequences where the batch permits it. Single-sequence grouping won the mixed bidirectional D64 cases. No mixed causal training result justified changing the sublayer default.
- **Coverage limits.** Paired Q/KV cross-attention samples, sink logits and native row-scaled MXFP8 Q/K have additional tests in [the direct plan suite](../../tests/test_flash_attention_plans.py). There are no throughput claims for those variants here. No FA2 or external FA4 comparisons, laptop measurements, optimizer steps or accuracy studies are included.

## Reproduce

Run each command on an idle SM120 device. A fresh temporary cache is used per case. The first six recorded runs predate the combined BF16 and causal query-order candidates, so current reruns can choose these additional plans. The next two commands exercise the added choices and the last command checks unseen lengths. The calibration phase uses four interleaved blocks without gaps. Confirmation uses `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four seconds between blocks and four replays per observation.

```bash
python -m benchmarks.attention_plan_matrix layer layer_eval --mask bidi > panelB.jsonl
python -m benchmarks.attention_plan_matrix layer layer_eval --mask causal > panelC.jsonl
python -m benchmarks.attention_plan_matrix layer layer_eval --uniform --mask bidi > uniformB.jsonl
python -m benchmarks.attention_plan_matrix layer layer_eval --uniform --mask causal > uniformC.jsonl
python -m benchmarks.attention_plan_matrix bf16 bf16_eval inference --mask bidi > directB.jsonl
python -m benchmarks.attention_plan_matrix bf16 bf16_eval inference --mask causal > directC.jsonl
python -m benchmarks.attention_plan_matrix bf16 --dim 64 --compiled > combo.jsonl
python -m benchmarks.attention_plan_matrix layer_eval inference layer --mask causal > reverse.jsonl
python -m benchmarks.attention_plan_matrix inference bf16 --mask causal --dim 64 --holdout --compiled > heldout.jsonl
```

For a shorter check add `--screen` to omit spaced confirmation or restrict head geometry using `--kv 2 --dim 128`. The compressed artifact adds a `run` field matching the output filename stem.
