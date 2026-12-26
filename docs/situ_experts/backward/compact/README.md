# Sparse SiTU forward and compiled BF16 backward

The 128-expert forward regression was mostly in finding the current weight
scales and rereading the weights for the pack. With 8,192 tokens at width
768 and top-4, each H128 expert has 256 slots. Forward went from 233.7 to
204.6 µs, or 0.994× the fused baseline. Backward reached 1.674× and the
complete routed operation reached 1.371×.

## Forward profile

The [before and after timelines](forward.json) show median durations over
12 compiled graph replays on GPU 0. These are diagnostic measurements.
The speedups below use separate paired CUDA event runs.

| E128, D768, 8K | Before µs | After µs |
|---|---:|---:|
| Maxima and token equalization | 61.3 | 63.5 |
| Final reduction | 14.8 | 2.4 |
| X preparation | 10.6 | 10.8 |
| Gate/up weight pack | 46.0 | 26.8 |
| Down weight pack | 22.5 | 20.7 |
| Full forward span | 231.7 | 201.4 |

The original scan was already at 92% of measured DRAM throughput in
Nsight Compute. Each token still needs its own equalizer. Each weight
tensor only needs a single maximum. A warp now scans 2,048 adjacent BF16
weights across row boundaries. At E128 that cuts weight partials from
131,072 to 18,432. The final three reductions read 26,624 partials including
X. Gate/up and down keep independent maxima and output scales. Aligned
grouped inputs use this path. Dense and unaligned inputs keep the original
row traversal.

The grid visits weight chunks in reverse order to favor reuse by the next
gate/up pack. In the initial graph screen the compact scan alone improved
E128 forward by 5.4%. Reversing it improved forward by 14.5%. Swapping the
order of the weight packs instead gave 9.5%. The timing change is
consistent with cache reuse. The traces do not establish a cache hit rate
for the new kernel.

## Fixed-route training graphs

[Raw timings and schedules](timings.json) compare the same NVFP4 square
weight schedule before and after the scan change. A separate measurement
compares it with NVFP4 forward and fused MXFP8 backward. Both include
current scaling, packing, shuffled gather, SiTU, combine, dX, both dW
products and dRoute. The functional output and upstream gradient are FP32.
Router decisions, shared expert and optimizer are outside the graphs.

| Tokens | D | E × slots | k | F vs previous NV | F vs MX | B vs MX | F+B vs MX |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 32 × 512 | 4 | 1.037× | 1.216× | 0.913× | 1.023× |
| 4,096 | 1024 | 64 × 512 | 8 | 1.047× | 1.056× | 1.637× | 1.409× |
| 7,680 | 768 | 36 × 1280 | 6 | 1.009× | 1.052× | 1.505× | 1.351× |
| 8,192 | 512 | 32 × 1024 | 4 | 1.017× | 1.100× | 1.128× | 1.119× |
| 8,192 | 768 | 128 × 256 | 4 | 1.145× | 0.994× | 1.674× | 1.371× |

All five optimized NV graphs matched the prior outputs and all four
gradients exactly on three RNG replays, including refreshed inputs and
partially zero gradients. The 1.35× backward target still misses on both
D512 cases. The [prior study](../presigned/README.md) includes 12K and 32K.

## Where to cast the gradient

The layer adds the shared expert in FP32 and returns BF16. Consequently
the gradient of the addition arrives through a BF16 conversion. The old
custom operation consumed FP32 dY and produced a BF16 copy alongside
the row pack. The compiled square-weight layer now expresses the BF16
conversion in the graph and uses the BF16 row pack directly. This allows
Inductor to eliminate the round trip. The functional API can receive
genuine FP32 gradients. The same change slowed its backward by 2–4% in
the preliminary comparison, so it keeps the fused cast. Eager behavior
and precision defaults stay unchanged.

[Screening data](screen.json) includes isolated pack timings in µs and
compiled graph medians in ms. The preliminary trials used short
interleaving without cooldowns. Wider transposes, paired derivative tile
sizes, bank permutations, unrolling and treating positive zero separately
in the guarded reciprocal did not show a reliable overall gain. The
`chain` comparison adds a precomputed shared tensor and converts to BF16.
`plain` uses the same schedules without this consumer.

The [cooled comparisons](layer.json) hold the square NV recipe fixed.
The only change is the gradient cast. We include the shared addition
and BF16 output with a precomputed shared value. Both graphs receive
BF16 upstream gradients. The output and all four routed gradients agree
exactly across three RNG replays per shape.

| Local tokens | D | Experts | Backward vs fused cast | F+B vs fused cast |
|---:|---:|---:|---:|---:|
| 4,096 | 512 | 32 | 1.045× | 1.029× |
| 8,192 | 512 | 32 | 1.064× | 1.040× |
| 8,192 | 768 | 128 | 1.085× | 1.043× |
| 7,680 | 768 | 36 | 1.079× | 1.052× |

These ratios apply only to the BF16 consumer. Multiplying them into
the FP32 table would mix timing boundaries.

## Complete training steps

The [252M full-step profile](profile/README.md) examines the router,
expert parameter layout and AdamW in this benchmark. The optional
diagnostic variants have separate timing results.

The paired tests alternate two live models on one RTX 5090. Each arm has
its own parameters, optimizer and RNG state, starts with identical weights,
and sees the same tokens in order. Each completes 10 warmup steps and 80
timed updates. Synchronized wall time includes the compiled model, routing,
both expert branches, backward, gradient clipping, AdamW and updating the
BF16 parameters. Batches reside on the GPU. Validation, logging, compilation
and data loading are excluded. Fullgraph compilation uses static shapes
and disables Inductor CUDA graphs. Only the routed microbenchmarks above
use explicit graph replay.

| Model | GPU | MX tokens/s | NV tokens/s | Paired speedup | Group range |
|---|---:|---:|---:|---:|---:|
| [30M](paired_small.json) | 1 | 349,771 | 354,975 | 1.017× | 0.997–1.021× |
| [252M](paired_large.json) | 0 | 125,100 | 126,168 | 1.015× | 1.007–1.018× |

Each comparison uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB and 4 s
between groups. A is the control. Samples average five full updates or
16 graph replays depending on the experiment. Tokens/s are pooled medians.
Speedup inverts the median across groups of the within-group median latency
ratios B/A. The two summaries need not have the same ratio. The advantage
was small and one 30M group favored MX. On the larger model the fixed-route
saving of 170 µs times six layers is about 1 ms of a 65 ms update. This
is a consistency check across two timing boundaries.

## Decoder learning

Each arm trained for 600 AdamW updates on TinyStories bytes. We used
16 sequences of 512 targets, 4,915,200 training targets per run and
131,072 held-out targets per evaluation. Both models use six causal
layers, head width 64, top-4 H128 experts and one shared SiTU-EDEN expert
at model width. The whole local batch forms one routing pool. We matched
seeds 711, 712 and 713, parameter initialization, byte stream, evaluation
targets, learning rate 0.0003, FP32 masters and optimizer state, betas
0.9 and 0.95, weight decay 0.1 and global gradient clipping at 1.

Only the routed recipe changes. MX uses NVFP4 with power-of-two factors
in forward and fused MXFP8 backward. NV uses square 4/6 weights, hidden
route gradients and RHT16 MS-EDEN. The shared expert stays fixed.
Consequently the quality comparison includes forward rounding differences.
The common evaluation runs the same BF16 experts on each checkpoint.
All six pairs have identical initial common scores and matching weight,
training and validation hashes. The audit flags the absence of mask hashes.
This task uses all next-byte targets without sampled masks.

| Model | Routed recipe | Mean validation loss | Accuracy | Common loss | Common accuracy |
|---|---|---:|---:|---:|---:|
| 30.2M, D512 E16 | MX | 1.01854 | 69.149% | 1.01662 | 69.198% |
| 30.2M, D512 E16 | NV | 1.02019 | 68.961% | 1.01782 | 69.053% |
| 251.8M, D768 E128 | MX | 1.00765 | 69.312% | 1.00699 | 69.318% |
| 251.8M, D768 E128 | NV | 1.01133 | 69.331% | 1.01097 | 69.367% |

On the larger decoder NV finished with higher native loss on all three
seeds, by 0.00235, 0.00171 and 0.00699 nats. The mean accuracy difference
was +0.019 percentage points. At 30M the loss differences changed sign
across seeds. The study supports short-run stability with a small loss
penalty at 252M. It cannot establish long-run equivalence or Muon quality.

[30M traces](train_30m.json) and [audit](audit_30m.json) ·
[252M traces](train_252m.json) and [audit](audit_252m.json).
These learning curves use the compact peak scan before the final cast
optimization. We checked the cast change separately for exact output
and gradient agreement and included it in the paired speed test.

## Reproduction

Run on one idle SM120 GPU with Torch 2.15.0+cu132, CuTe DSL 4.9 and the
local TinyStories training file. Use `--tokens` to choose another path.
The training benchmark uses the same update code as the learning study.

```bash
report=docs/situ_experts/backward/compact
out=$(mktemp -d)
python -m benchmarks.compare_situ_experts "$out/graphs.json" \
  --plans "$report/timings.json" --plan-shapes --route-gradient hidden \
  --rotation-size 16 --square-weights --control fused_mx --replays 16
for size in 30m 252m; do
  if [ "$size" = 30m ]; then
    width=512
    experts=16
    plan=docs/situ_experts/backward/square/train_plan.json
  else
    width=768
    experts=128
    plan="$report/large_plan.json"
  fi
  python -m benchmarks.compare_situ_training "$out/$size-paired.json" \
    --expert-width "$width" --expert-count "$experts" --expert-plan "$plan"
  python -m benchmarks.train_dense_situ fused_mx "$out/$size" --experts \
    --batch 16 --expert-width "$width" --expert-count "$experts"
  python -m benchmarks.train_dense_situ hidden "$out/$size" --experts \
    --batch 16 --expert-width "$width" --expert-count "$experts" \
    --expert-plan "$plan" --rotation-size 16 --square-weights
done
```

Use `--include-forward` with `benchmarks.report_situ_experts` to include
the forward kernels and span when processing a new Nsight Systems trace.
