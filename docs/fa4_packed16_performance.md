# Long packed attention on the RTX 5070 Laptop

Across 20 batch-16 workloads, the median training speedup over forced Torch FA2 was **1.023×**. The median against pinned FA4 was **1.000×**. Each shape has equal weight. These packed batches use general SM120 dispatch. The specialized short packed backward accepts at most eight sequences and 1,024 total tokens. The 1.79× speedup over FA2 on two short sequences measures that different schedule. [Short packed measurements](flash_attention.md)

## Workloads and timing

The two matched profiles each contain 20,480 tokens and eight query heads. The first ranges from 512 to 2,048 tokens per sequence. The second ranges from 16 to 8,192 and includes a 4,096-token sequence. Despite identical token totals, the second has 3.19× as many bidirectional query/key pairs. Both profiles cover every combination of bidirectional/causal, MHA (8:8)/GQA (8:2), and head width 64/128. Four additional cases have **all 16 sequences between 2,048 and 4,096**, totaling 49,152 tokens. These four cover every pair of mask, grouping and width settings. Q and KV lengths match within each sequence. Cross-attention remains in the existing small detector benchmark.

The RTX wheel, FA4 at `064643897f27c3d7b2058743d9e4dbdbf0d66325`, and forced PyTorch FlashAttention used identical seeded BF16 operands on Torch 2.15.0+cu132. CUDA graph symbols verified the native Torch FA2 forward and backward. All timed outputs and gradients were checked against chunked FP32 attention. Training includes forward and dQ/dK/dV and, for a supplied trainable sink, dSink. Each initial ordinary comparison used six CUDA-event blocks of eight warmed graph replays. Every shuffled backend order was also measured in reverse. Speedup is the median paired baseline time divided by RTX time. Clocks were unmanaged. These timings cover isolated attention on a single laptop. [Kernel symbols, per-block latencies, FP32 errors and environment](fa4_packed16_5070.json)

## Ordinary attention

| Max S | Mask / heads | RTX forward ms | Forward vs FA4 | Forward vs FA2 | RTX training ms | Training vs FA4 | Training vs FA2 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2048 | bidi MHA64 | 1.42 | 1.002× | 1.033× | 5.93 | 0.998× | 1.014× |
| 2048 | bidi MHA128 | 3.17 | 0.992× | 1.048× | 12.37 | 0.940× | 0.993× |
| 2048 | bidi GQA64 | 1.40 | 1.003× | 1.056× | 5.85 | 0.992× | 1.072× |
| 2048 | bidi GQA128 | 3.11 | 0.991× | 1.098× | 12.31 | 0.958× | 1.017× |
| 2048 | causal MHA64 | 0.82 | 1.005× | 1.063× | 3.83 | 0.995× | 1.001× |
| 2048 | causal MHA128 | 1.60 | 1.012× | 1.252× | 7.29 | 1.022× | 1.028× |
| 2048 | causal GQA64 | 0.75 | 1.001× | 1.150× | 3.64 | 0.994× | 1.067× |
| 2048 | causal GQA128 | 1.57 | 0.996× | 1.203× | 7.26 | 0.984× | 1.079× |
| 4096 | bidi MHA128 | 17.98 | 1.000× | 1.050× | 74.10 | 1.000× | 1.028× |
| 4096 | bidi GQA64 | 9.75 | 0.999× | 1.043× | 37.72 | 1.000× | 1.007× |
| 4096 | causal MHA64 | 5.24 | 1.000× | 1.051× | 20.80 | 0.999× | 0.992× |
| 4096 | causal GQA128 | 10.48 | 1.000× | 1.098× | 41.66 | 1.006× | 1.036× |
| 8192 | bidi MHA64 | 4.68 | 0.995× | 1.033× | 17.95 | 1.000× | 1.009× |
| 8192 | bidi MHA128 | 10.67 | 0.998× | 1.027× | 41.08 | 0.999× | 1.019× |
| 8192 | bidi GQA64 | 5.67 | 1.003× | 1.039× | 20.93 | 1.000× | 1.010× |
| 8192 | bidi GQA128 | 11.70 | 1.000× | 1.046× | 42.30 | 1.001× | 1.055× |
| 8192 | causal MHA64 | 3.09 | 1.008× | 1.087× | 11.59 | 1.000× | 1.010× |
| 8192 | causal MHA128 | 6.20 | 0.998× | 1.028× | 22.79 | 1.000× | 1.030× |
| 8192 | causal GQA64 | 2.92 | 0.993× | 1.084× | 11.27 | 1.001× | 1.027× |
| 8192 | causal GQA128 | 6.04 | 1.003× | 1.083× | 23.03 | 1.002× | 1.050× |

Across the initial 20 cases, forward speedup over FA2 had a median of **1.054×**, while forward plus backward had a median of **1.023×** and a range of **0.992–1.079×**. Only five training cases cleared 1.05×. On the 8K-tail profile, ordinary RTX training stayed within 0.2% of pinned FA4 after rounding. With equal token totals, bidirectional MHA128 took 12.37 ms on the 2K profile and 41.08 ms on the 8K profile. Token count alone misses the extra query/key pairs in the long sequences.

The largest initial training regression at the 2,048-token maximum was bidirectional MHA128, at 0.940× pinned FA4. A targeted repeat used the same inputs with a fresh process, a different timing-order seed, and twelve blocks. It measured 0.999× FA4 and 1.017× Torch FA2. Both results are retained in the raw evidence.

## Cost of sink semantics

The following timings describe the first corrected sink release. The [subsequent kernel optimization](fa4_sink_optimization.md) measures the current implementation on the same four workloads.

The four extra cases compare ordinary RTX, a fixed zero-logit/zero-value sink, and a supplied per-query logit with dSink. Supplied logits are centered near the log of each sequence's key count, so they can take appreciable probability mass. Each latency multiple pairs sink-enabled time with ordinary time in the same timing block. These ratios measure the price of enabling the feature. All three modes run in the same qualified RTX build. Each case used six blocks of four replays.

| Max S | Mask / heads | Ordinary training ms | Fixed zero ms | Supplied ms | Fixed / ordinary | Supplied / ordinary |
|---:|---|---:|---:|---:|---:|---:|
| 2048 | bidi MHA64 | 6.53 | 14.29 | 15.60 | 2.23× | 2.35× |
| 2048 | causal GQA128 | 7.45 | 16.12 | 16.09 | 2.15× | 2.10× |
| 8192 | causal MHA128 | 22.32 | 54.19 | 55.24 | 2.45× | 2.53× |
| 8192 | bidi GQA64 | 20.79 | 52.52 | 54.42 | 2.53× | 2.61× |

## Routine and release coverage

Run `--suite screen` for routine comparisons. Its **15 cases** include the five original cases, eight batch-16 cases that cover every pair of distribution, mask, grouping and width, and two sustained-long cases. Interactions involving three or four factors can escape that smaller screen. Use `--suite packed16` for the full 20-case packed study after dispatch or kernel changes. Use `--suite sink16` when sink code changes. All suites use fixed cases and schedules. A case with more than 5% slower median training latency merits a targeted fresh-order retest before labeling it a regression. Use the per-block ratios to check consistency.

```bash
python benchmarks/bench_rtx_fa4.py --suite screen --fa4-source /path/to/pinned/fa4 --output /tmp/screen.json
python benchmarks/bench_rtx_fa4.py --suite packed16 --fa4-source /path/to/pinned/fa4 --output /tmp/packed16.json
python benchmarks/bench_rtx_fa4.py --suite sink16 --replays 4 --output /tmp/sink16.json
python benchmarks/bench_rtx_fa4.py --cases b16_2k_bidi_mha128 --pairs 6 --order-seed 127 \
    --fa4-source /path/to/pinned/fa4 --output /tmp/recheck.json
```

These measurements use one GQA ratio and three synthetic length distributions. Absolute speed on desktop GPUs, heavily padded host bounds, continuously changing offsets, and full model steps requires separate measurement.
