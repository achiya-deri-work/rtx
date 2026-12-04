# Autotuned Q/K prologue training on the RTX 5070 Laptop

The benchmark compares the previous autotuned Q/K prologue at `005bd1f` with the forward formula and backward head-tile search at `c9b2392`. Both revisions run the public `rtx.qknorm_rope_scale` on the same GPU and seeded inputs. Each case trains Q, K, both channel-affine vectors, and the per-query-head log-gain. RoPE tables are fixed during timing.

## Performance

| Packed tokens | Dense training | MXFP8 training | Forward, both formats | Backward, both formats | Training, both formats |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.042× | 1.223× | 1.013× | 1.241× | 1.129× |
| 4,096 | 0.979× | 1.221× | 1.092× | 1.075× | 1.093× |
| 8,192 | 1.050× | 1.139× | 1.118× | 1.045× | 1.094× |
| 32,768 | 0.987× | 1.055× | 1.053× | 1.055× | 1.020× |
| All | **1.014×** | **1.157×** | **1.068×** | **1.101×** | **1.083×** |

MXFP8 forward averaged 1.117× and backward averaged 1.183×. Dense forward and backward averaged 1.021× and 1.025×. The median per-workload training speedup was 1.036× across formats. Of 144 training ratios, 67 were above 1.05×, 55 were between 0.95× and 1.05×, and 22 were below 0.95×. Both the raw sweep and the independent repeats include workloads where the previous implementation won.

At 32,768 tokens, 64 heads and width 128, dense joint latency was 17.45 ms before and 16.85 ms after. MXFP8 joint latency was 18.24 ms before and 19.39 ms after. On that MXFP8 case forward was essentially even at 4.82 ms versus 4.80 ms, while backward rose from 11.03 ms to 12.67 ms. Head sharing helped some shapes but its benefit did not increase consistently with head count. Across the 12 MXFP8 geometries at each head count the training speedups for 1, 4, 8, 16, 32 and 64 heads were 1.452×, 1.237×, 1.159×, 1.117×, 0.989× and 1.046× respectively.

[All 144 workloads, selected schedules and latencies](timings.csv) · [Raw CUDA-event samples, selection receipts, numerical comparisons and qualification logs](evidence.tar.gz)

## Measurement

The matrix crosses 512, 4,096, 8,192, and 32,768 packed tokens with 1, 4, 8, 16, 32, and 64 heads per branch, and widths 32, 64, and 128. Both branches receive contiguous BF16 activations. Half the cases write dense BF16 and half write MXFP8 with output-only backward. A BF16 upstream gradient is supplied directly to both outputs. The measured operation ends after the Q/K prologue gradients. The synthetic optimizer check uses a separate attention workload.

Each revision starts in a fresh process with isolated Triton and RTX caches. The quick policy allows eight trials and 15 seconds per selection. Q and K make separate forward and backward selections. The warmed graphs measure forward alone, backward from a retained forward, and forward plus backward in one capture. Each median uses seven CUDA-event samples with 12 replays per sample. Compilation and first-hit tuning are outside those medians.

The CSV records the actual Q and K schedules and both revisions' median latencies in microseconds. Each speedup divides the previous latency by the new latency for the same graph. Summary values are unweighted geometric means of these paired ratios. Larger values are better.

We repeated 12 distinct cases in reversed revision order using the stored winners, five warmups, nine samples and 32 replays per sample. These cover noisy training ratios, the two largest training regressions by ratio, the maximum size in each format, and three individual-phase outliers. Where a first-hit timing fallback had left no disk winner, the repeat exercised normal selection again. The table and CSV use the independent repeat for all 12 cases. The CSV also preserves each original training ratio. For example, the apparent 19.71× dense training win at 512 × 64 × 64 became 0.83× on repeat. Before rechecks the full-sweep training geometric mean was 1.103×.

## What the tuner selected

| First-pass selection | Prepared affine / original layout | Direct | On-chip fold | Grouped backward |
|---|---:|---:|---:|---:|
| Q forward | 37 | 53 | 54 | — |
| K forward | 52 | 43 | 49 | — |
| Q backward | 105 | — | — | 39 |
| K backward | 106 | — | — | 38 |

In backward the original layout assigns one head per block. Head grouping won 77 of the 240 eligible Q or K selections at multiple heads. The revised tuner installed 506 winners and used a correctness-checked fallback for 70 selections with unstable timing. Its second call to all 576 selections hit the process cache. The previous revision installed 507, reused 48 selections within the first call and used 21 timing fallbacks. The median first call for both branches took 0.87 seconds forward and 0.84 seconds backward on the new revision. Fresh compile costs vary with geometry and the state of the Triton cache.

The candidate's trial receipts contain 4,500 successful observations and four out-of-memory trials while tuning on the 8 GB device. The baseline recorded one out-of-memory trial. Both revisions completed every workload with a usable schedule. Neither set of trial receipts recorded a numerical rejection.

## Numerical coverage

All 135 focused tests passed on both Torch 2.14.1+cu132 and 2.15.0+cu132. Coverage includes half-split rotations with independent Q/K tables, strided inputs, trainable sine/cosine, parameter-only gradients, dense and both MXFP8 saved-state modes, and forced grouped kernels with partial head and token tiles. An additional Inductor full-graph check used 97 query tokens with seven heads and 117 key tokens with three heads. Eager and compiled outputs and gradients agreed to a maximum absolute difference of 7.63e−6 across both versions and output formats.

Across the full timing sweep, up to 33 evenly spaced samples per tensor matched for dense outputs, MXFP8 payload and scale bytes, and both input gradients. The largest sampled parameter-gradient relative L2 difference between revisions was 0.0189% for MXFP8 and 0.000102% for dense. These compare implementations at the same precision. The separate AdamW check below compares each precision with an unfused FP32 reference.

Each arm trained its own affine and log-gain for 12 AdamW steps on identical synthetic BF16-representable inputs with two sequences of 512 tokens and four heads. Entries are relative L2 errors and each cell lists dense BF16 / output-only MXFP8. All entries matched the published fixed-schedule results to the three decimal places shown.

| Width | Q/K input gradients | Affine updates | Log-gain updates |
|---:|---:|---:|---:|
| 32 | 0.381% / 4.819% | 0.013% / 0.231% | 0.005% / 0.075% |
| 64 | 0.378% / 4.735% | 0.012% / 0.176% | 0.002% / 0.034% |
| 128 | 0.378% / 4.711% | 0.010% / 0.159% | 0.002% / 0.034% |

## Reproduction

Use two source trees, one with the baseline package and one with the candidate. From the candidate checkout run

```bash
mkdir -p /tmp/qk-prologue-005bd1f
git archive 005bd1f rtx | tar -x -C /tmp/qk-prologue-005bd1f
python benchmarks/bench_qk_training_autotune.py \
  --baseline-root /tmp/qk-prologue-005bd1f --candidate-root . \
  --output-dir /tmp/qk-training-results --suite full \
  --memory-fraction .99 --warmup 2 --samples 7 --replays 12
PYTHONPATH=. python benchmarks/check_qk_prologue_updates.py --autotune
```
