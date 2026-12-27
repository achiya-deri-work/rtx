# 1B encoder training after four kernel changes

[Interactive profiles](../index.html) · [Control](control/operations.csv) · [Optimized](operations.csv) · [Kernel resources](kernels.csv) · [Raw timings, plans and screening results](evidence.json.gz)

The [same 1B checkpoint and data](../README.md) reached **256.6k tokens/s on GPU 0** and **266.3k on GPU 1** with the optimized stack. Both RTX 5090s trained independently. Each update processes 100 complete sequences of 512 bytes, with 2,048 rows per expert, no padding and no gradient accumulation. The projection and expert kernels see the full batch. Attention still uses two groups of 50 complete sequences.

## Training loop

These runs restore step 2,499. Timing includes fetching device-resident inputs, forward, backward, clipping, FP32-state Muon and AdamW, weight packing and metric readback. Compilation, tuning, graph capture, validation and checkpoint I/O are excluded. Each window starts after 10 warmup updates. Timing runs are sequential per board.

| GPU | Stack | Measured updates | F+B ms | Optimizer ms | Wall ms | p50 / p95 / p99 ms | k tokens/s |
|---|---|---:|---:|---:|---:|---|---:|
| 0 | Original | 440 | 190.28 | 41.88 | 232.22 | 232.27 / 233.32 / 233.66 | 220.48 |
| 0 | Optimized | 440 | 157.20 | 42.26 | 199.52 | 199.79 / 200.80 / 201.09 | 256.62 |
| 1 | Original | 140 | 185.69 | 39.92 | 225.66 | 225.62 / 226.43 / 226.51 | 226.89 |
| 1 | Optimized | 440 | 151.84 | 40.32 | 192.23 | 192.19 / 192.90 / 193.40 | 266.35 |

GPU 0 gained 16.4%. Over GPU 1's matching first 140 measured updates the optimized schedule reached 266.23k tokens/s, a 17.3% gain. The post-capture allocation counter held at 11.73 GiB. It excludes graph temporaries that replay at fixed addresses. See the [pool breakdown](../../split_muon/README.md#memory). Peak reserved memory on GPU 0 rose from 29.52 to 30.38 GiB. The allocator retains blocks from tuning and capture.

## Incremental changes on GPU 0

All rows below use the same 170 updates after warmup. The schedule changes accumulate from top to bottom.

| Last change included | Wall ms | F+B ms | k tokens/s | Incremental speedup |
|---|---:|---:|---:|---:|
| Original | 231.50 | 189.67 | 221.16 | — |
| Fused QB | 211.57 | 169.10 | 242.00 | +9.42% |
| Joint QKV gradients | 205.38 | 163.29 | 249.29 | +3.01% |
| Autotuned expert scratch | 200.92 | 159.23 | 254.83 | +2.22% |
| Staged attention backward | 198.41 | 156.60 | 258.05 | +1.27% |

## Where time went

Five live Nsight Systems steps per schedule on GPU 0. The [control](control/kernels.csv) has 34,201 kernel launches and the [optimized trace](kernels.csv) has 35,779. Concurrent kernels split elapsed time equally. The captured updates took 234.39 and 203.44 ms including gaps. Use the unprofiled runs above for throughput.

| Operation across 12 layers | Original ms | Optimized ms |
|---|---:|---:|
| QB column quantiles | 23.09 | 0.83 |
| QB row quantiles | 1.24 | 1.57 |
| Quota repair | 8.74 | 9.02 |
| QKV gradient join | 4.77 | 0 |
| Inverse RoPE and QK norm | 6.22 | 5.85 |
| QKV gradient quantization | 6.10 | 5.95 |
| Expert down projection and combine | 6.74 | 4.30 |
| Expert gate/up input gradient and reduction | 7.11 | 5.38 |
| MXFP8 attention backward core | 12.40 | 10.35 |
| **Full forward** | **80.85** | **57.01** |
| **Full backward** | **108.73** | **99.65** |
| **Optimizer** | **40.69** | **40.73** |
| Copies, clears and gaps | 4.12 | 6.06 |

1. **Router.** The row pass stores contiguous expert-major FP32 columns. The byte selector caches up to 50 keys per lane in registers and uses shared memory for the tail on larger tiles. Dispatch now includes flat pools of 4,096–65,536 tokens with 32–128 experts. The per-sequence Sinkhorn, global pool and repair policy stay intact.
2. **Projection backward.** Each group writes into its own section of a joint BF16 dQKV tensor. The inverse kernel writes dQ and updates dK in place. dV already occupies its destination. This removes the large slice and join operations. Two small gain-gradient sums cost 0.018 ms. Both NVFP4 gradient fits retain the full-batch peaks, transformations and rounding. We kept the forward join because the alternative changed the first live loss from 0.075147 to 0.075115.
3. **Experts.** The optimizer publishes unchanged 128-channel weight panels. The tuner chose 64-column BF16 scratch for all 12 routed H256 layers, halving the temporary from 50 to 25 MiB per panel. Extra launches paid off in both directions. The post-capture allocation counter did not change.
4. **Attention.** The 50 × 512, 16-head, D64 bidirectional schedule stages softmax statistics and caps registers at 224. The screen tried 26 backward choices and four additional inverse configurations. The winning retest on fresh inputs ran 1.141× as fast as the old grouped backward, with maximum relative L2 error 7.2e-6 across returned gradients. Probe index 47 became library index 40, paired with inverse 2. On GPU 1 this last change alone moved the full update from 194.66 to 192.23 ms over 440 measured updates.

## Numerical checks and limits

All timing arms reproduced the first training loss 0.0751472041, accuracy 97.350645% and the assignment digest across all layers. Replayed full-graph tests use fresh activations, gain parameters and gradients. The grouped path requires exact forward equality and gradient relative L2 error at most 1e-4 against the previous path.

After 450 updates on GPU 0 the original validation loss and accuracy were 0.105644 and 96.7857%. The optimized run reached 0.106243 and 96.7110%. On GPU 1 the optimized run reached 0.104142 and 96.9156%. These are short stability checks. The runs do not establish convergence parity or a new time to 97.5% accuracy. The hardware counters in the earlier study apply to the original kernels only.

## Reproduction

Use the [original replay instructions](../README.md#replay) and a separate output directory for each run. The evidence bundle records the flags for each arm, including the control. For the optimized replay replace `--legacy-qb` in the argument array with `--joint --panels auto --backward 40 --inverse 2`. Use `--steps 450 --signature "$CONTROL/signature.json"` with the original replay directory in `CONTROL`. The training driver selects joint gradients for the 2,048-row arm. The optimizer tunes the scratch width independently.

Use `python -m benchmarks.probe_packed_expert_panels panels.json` and `python -m benchmarks.probe_packed_qkv_schedules schedules.json` on one idle GPU for the isolated screens. The attention probe uses temporary table indices. Compare schedule descriptions when interpreting its results.
