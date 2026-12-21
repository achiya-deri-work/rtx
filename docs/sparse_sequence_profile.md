# 303M sparse MLM GPU profile

[Interactive comparison](sparse_sequence_profile/index.html) · [Operations CSV](sparse_sequence_profile/operations.csv) · [Training, paired samples and held-out results](sparse_sequence_profile/study.json) · [Step and counter summaries](sparse_sequence_profile/summary.json)

**4× Sequence is the throughput choice. 2× Sequence has the best matched-token loss.**
When changing the number of companions at inference matters, the randomized
training option now costs about 3.3% of steady throughput relative to fixed 4×.
The randomized comparison covers one seed. All sequences here have 512 tokens.

## Fixed sequence training

Both configurations use per-sample Sinkhorn. Each group of 15 sequences has its
own QB prices, top-4 choices and quota repair. That gives exactly 512 slots per
expert per group. Experts execute together in one grouped batch per layer.
2× and 4× count windows of 7,680 tokens. They change the batch size, keeping
sequence length fixed.

| At 92.16M tokens | 2× Sequence | 4× Sequence |
|---|---:|---:|
| Sequences / tokens per update | 30 / 15,360 | 60 / 30,720 |
| Updates / saves | 6,000 / 12 | 3,000 / 6 |
| Training kTok/s | 406.5 | 475.6 |
| With validation and saves, kTok/s | 391.4 | 462.5 |
| Peak allocated GiB | 5.31 | 5.62 |
| Validation loss / accuracy | 0.55072 / 83.86% | 0.56188 / 83.37% |
| Unseen loss / accuracy | 0.39739 / 88.31% | 0.40707 / 87.94% |

These are means from the existing runs for seeds 841, 842 and 843.
The devices matched within each seed. Training throughput improved by
16.2–18.0% in all three pairs. With the same peak LR of 0.00035 the larger
batch gives Muon and AdamW half the updates. This comparison does not isolate
the effects of gradient noise, update count and scheduling.

The model has 302,625,040 parameters with 38,383,888 active per token, eight
blocks, width 768, bidirectional 12-head MXFP8 attention at head width 64,
vector QKV, warp RMSNorm, 60 routed SwiGLU experts of width 256 and no
shared expert. Expert forward uses NVFP4 with hybrid outer scales, backward
uses MXFP8. Each expert matrix uses full split Muon with Nesterov and five
Newton–Schulz iterations. The other parameters use FP32 AdamW.

## What scales

Mean CUDA event times on the final seed 843 weights, in milliseconds.
Each model step includes gradient publication and accuracy. The update includes
norm, clip, both optimizers, parameter publication and hybrid scale refresh.

| GPU work | 2× | 4× | Two 2× updates |
|---|---:|---:|---:|
| Model forward and backward | 26.103 | 52.816 | 52.206 |
| Optimizer | 11.044 | 11.001 | 22.088 |
| Full update | 37.147 | 63.817 | 74.294 |
| Median / p95 for one update | 37.20 / 37.30 | 63.89 / 64.03 | — |

At matched tokens, 4× saves 11.09 ms of optimizer time and spends 0.61 ms
more on the model. Its GPU throughput advantage is 16.4%. The sequential
repair loop averaged 5.15 rounds per layer at 2× and 6.03 at 4×. These are
the rounds until all pools finish, including the slowest pool.

### Nsight Systems attribution

The table shows ten-step means in milliseconds. Each simultaneous GPU interval
is divided equally across its active kernels and copies. Adding raw Muon
durations would overstate its contribution by about 5.2 ms at 2× and 5.1 ms
at 4×. The final column compares equal work. Positive values favor 4×.

| Component | 2× fwd | 2× bwd | 4× fwd | 4× bwd | Saved ms per 30,720 tokens |
|---|---:|---:|---:|---:|---:|
| Attention including projections | 2.230 | 7.244 | 4.702 | 15.039 | −0.79 |
| Routed experts | 2.458 | 7.040 | 5.658 | 14.517 | −1.18 |
| Affinities and routing metadata | 0.408 | 0.716 | 0.718 | 1.177 | +0.35 |
| Sinkhorn | 0.376 | 0.582 | 0.682 | 0.904 | +0.33 |
| QB and initial selection | 0.829 | — | 1.411 | — | +0.25 |
| Quota repair | 1.203 | — | 1.957 | — | +0.45 |
| RMSNorm and residual | 0.494 | 1.192 | 1.487 | 2.611 | −0.73 |
| LM head and loss | 0.106 | 0.229 | 0.228 | 0.619 | −0.18 |
| Gradient copies and metrics | — | 0.089 | — | 0.101 | +0.08 |
| **Kernel totals** | **8.104** | **17.090** | **16.843** | **34.969** | **−1.42** |

| Remaining time | 2× ms | 4× ms |
|---|---:|---:|
| Model copies, clears and gaps | 0.680 | 0.764 |
| Muon | 9.951 | 9.945 |
| Gradient norm, clip, AdamW, writes and scale refresh | 0.928 | 0.923 |
| Update copies, clears and gaps | 0.069 | 0.069 |
| **Full trace** | **36.822** | **63.512** |

Backend time includes the optimizer. RTX CuTe covers 29.89 / 50.90 ms,
RTX Triton 2.57 / 5.06 ms, Inductor Triton 1.50 / 3.64 ms, vendor GEMMs
0.99 / 1.88 ms and ATen CUDA 1.13 / 1.20 ms respectively. In particular
the attention output projection still has Triton kernels. The dominant
expert preparation and reduction kernels already use CuTe.

## Hardware counters

Single-pass DRAM bytes for one matched replay, in decimal GB. These are
sums over profiled kernels. CUDA copy engines, graph conditions and host
transfers are outside the counts. Cache writebacks can land on a later
kernel. Use these for traffic comparisons, not as a wall-clock bandwidth meter.

| Phase | 2× read | 2× write | 4× read | 4× write |
|---|---:|---:|---:|---:|
| Forward | 2.31 | 4.39 | 7.70 | 9.13 |
| Backward | 11.45 | 7.51 | 25.59 | 14.46 |
| Update | 4.43 | 6.93 | 4.43 | 6.97 |
| Total | 18.19 | 18.82 | 37.71 | 30.55 |

For 30,720 tokens the optimizer saves about 11.3 GB, while model traffic
increases by 5.6 GB. The expert backward alone moves 10.62 / 21.49 GB.
The larger batch increases the footprint of intermediate tensors. Separating
cache effects from schedule changes needs an intervention at fixed shape.

### Utilization by kernel family

Each cell shows 2× / 4×, in percent. DRAM measures throughput relative to
sustained peak. Occupancy is the fraction of active warps relative to the
hardware limit. Tensor activity is the fraction of active tensor pipe cycles.
The separate single-pass occupancy measurements replace the inconsistent
multi-pass readings, which are retained only in the raw launch files.

| Operation | DRAM | Occupancy | Tensor activity |
|---|---:|---:|---:|
| QKV forward GEMM | 50.7 / 56.4 | 18.2 / 18.5 | 74.4 / 70.4 |
| MXFP8 attention forward | 24.8 / 31.3 | 15.7 / 16.1 | 34.9 / 37.4 |
| MXFP8 attention backward | 47.0 / 48.6 | 16.4 / 16.4 | 25.6 / 27.5 |
| Output projection dW | 11.1 / 11.4 | 14.0 / 14.1 | 42.8 / 43.2 |
| Expert gather and pack dY/X | 83.8 / 85.4 | 80.7 / 81.5 | — |
| Route weight gradient | 93.5 / 90.1 | 89.5 / 85.3 | — |
| GLU derivative and pack | 88.9 / 88.5 | 64.3 / 65.0 | — |
| Expert combine | 91.0 / 89.4 | 85.0 / 86.9 | — |
| QB column quantiles | 16.2 / 19.5 | 33.2 / 48.7 | — |
| Repair quotas | 7.7 / 13.5 | 17.9 / 29.6 | — |
| Muon Gram | 50.7 / 56.7 | 21.6 / 21.5 | 67.6 / 65.4 |
| Muon apply | 48.4 / 52.0 | 28.1 / 28.2 | 74.1 / 72.9 |

### Priorities from the original trace

[Follow-up measurements](sparse_sequence_optimizations.md) cover expert
backward, both attention operations and the residual fusion. The timings
below describe the original kernels. Choose a P0–P3 comparison in the
interactive view for the updated timelines. Only the original profiles
include Nsight Compute counters.

1. **Expert backward movement.** At 4×, gather and pack dY/X, route-weight
   gradients and the GLU derivative plus packing consume 3.88, 2.41 and
   2.10 ms. Together they move 12.73 GB with 85–90% DRAM throughput in
   the counter replay. Compare the 2× index reuse order at 2,048 slots and
   test eliminating a read of the saved projection. Preserve the actual
   rounded forward result in the route gradient. These are bandwidth-heavy
   kernels, so the goal is fewer bytes.
2. **Attention backward.** The core takes 3.83 ms, output projection dW
   another 2.99 ms and QKV packing 1.90 ms. Output dW has 43% tensor
   activity and 11% DRAM throughput. Test reduction tiling and split-K there
   before changing precision. The core shows 28% tensor activity and 49%
   DRAM throughput. Check warp stalls and overlap of reductions with GEMMs.
3. **Residual and expert combine.** Combine and the following residual
   plus RMSNorm cost 2.51 ms, both near 89% DRAM throughput. Check whether
   one materialized tensor can be removed without losing occupancy.
4. **Randomized repair.** Relative to fixed 4×, repair adds 0.81 ms,
   including 0.70 ms in quota kernels. The fixed 4× quota work spans
   about 482 small kernels per step, with low sustained SM and DRAM activity.
   Test reducing rounds of small launches or skipping completed pools.
   The wider expert bank adds another 0.91 ms across forward and backward.
   Its padding can only be removed if the execution layout changes.

Muon matters most at 2×. Its 9.95 ms includes about 2.57 ms in momentum
and norm, 2.08 ms in Gram, 0.86 ms in the polynomial, and 4.21 ms in
application and publication. Isolated kernel durations would give a
misleading estimate of a speedup because the streams overlap.

## Randomized hard groups

Ten stratified patterns repeat in random order, with independent within-step
permutations of the 60 sequences. The amount of data, input order, attention
boundaries, masking RNG, soft transport and optimizer recipe stay fixed.
Only hard assignment uses the permuted order. A pool rounds its hard rows
up to a multiple of 15. Dummy scores are uniform and their expert weights
and gradients are zero. The scheduled slots balance exactly. Counts of real
assignments can differ when there are dummies. A static bank of 2,176 slots
per expert replaces 2,048 in fixed 4×, so there is 6.25% more expert capacity.

The new selector keeps FP32 keys, loads prices by pool in the row kernel
and uses 256-thread blocks through 3,072 rows. Longer columns get one
1,024-thread block per expert and pool. The first multiple of 3,072 inside
a long pool identifies the owner without scanning the pool list. Quota
selection caches four items per thread, combines passes, and can exit
early. Early repair uses pool-local tie indices, skips the inactive tail and
reuses the tie table. The training integration expands a compact GPU schedule
once per step and shares the result across all eight layers.

| Full model on the same randomized weights | Original ms | Optimized ms |
|---|---:|---:|
| Column quantiles alone | 7.836 | 1.085 |
| All QB including column quantiles | 8.706 | 1.711 |
| Repair | 3.642 | 2.768 |
| Mean full step from CUDA events | 73.310 | 65.868 |
| p95 full step | 83.46 | 66.52 |

Each pattern below has five GPU timings from the replay series. This table
includes the full model and update. Timing at zero LR holds the starting
weights fixed. The paired test below separately exercises nonzero updates.

| Hard pools over 60 samples | Original ms | Optimized ms |
|---|---:|---:|
| 60 × 1 | 68.12 | 66.52 |
| 20 × 3 | 66.28 | 65.44 |
| 12 × 5 | 70.28 | 65.23 |
| 4 × 15 | 70.58 | 65.68 |
| 2 × 30 | 74.11 | 65.65 |
| 1 × 60 | 83.47 | 66.11 |
| 45 + 15 | 79.11 | 65.97 |
| 30 + 15 + 15 | 74.31 | 65.51 |
| Mixed 13 pools | 75.49 | 66.46 |
| Mixed 16 pools | 71.36 | 66.12 |

The independent paired test ran ABBABAAB, BAABABBA, BAABABBA, ABBABAAB
with four-second gaps. A and B shared the original host layout builder.
Each sample reset the model and optimizer, then ran all ten patterns with
LR 0.000035. The medians were 722.76 and 648.33 ms per ten updates, or
**1.115× throughput**. All four blocks gave a latency ratio between 0.8964
and 0.8973. Both arms excluded the new GPU layout expansion.

Every pattern matched on hard assignments, rounds, loss and correct prediction
count from equal starting weights. The absolute L2 distance between FP32
master parameters after one update averaged 0.01760 for two original replays
and 0.01755 for original versus optimized. This model is not bitwise
deterministic. In a separate router-only check, relative gradient L2 error
against FP32 transport with the same selected experts was below 1.36e−7.

### Real training and evaluation

| Seed 843, 3,000 updates | Original | Optimized |
|---|---:|---:|
| Median between saves, kTok/s | 413.2 | 460.3 |
| All training intervals, kTok/s | 410.7 | 436.8 |
| Including validation and saves, kTok/s | 397.6 | 420.1 |
| Peak allocated GiB | 5.61 | 5.69 |
| Validation loss / accuracy | 0.55948 / 83.41% | 0.55995 / 83.50% |
| Unseen, 15-sequence pools | 0.41062 / 87.68% | 0.40716 / 87.87% |
| Unseen, singleton pools | 0.41235 / 87.67% | 0.40800 / 87.88% |
| Unseen, 60-sequence pools | 0.41043 / 87.68% | 0.40686 / 87.85% |

The old and new runs have the same initialization, training stream digest,
all 3,000 grouping plans and held-out stream. The unseen set has 420 documents
and 32,351 masked targets. The fixed validation policy uses 15-sequence
pools. The single-seed quality differences are too small to attribute to
the implementation. Replacing companions still flips 1.71% of predictions
with groups of 15, versus zero with singleton groups.

The median excludes the first 50 updates and the first 50 after each save.
The optimized run dropped to 227–359 kTok/s in those post-save windows.
The asynchronous SSD writes took 2.0–4.5 seconds and overlapped those windows.
The archive queue itself waited less than 1 ms per checkpoint. The full
training gain was 6.3%, with a 5.7% gain including validation and saves.
These were separate runs with different I/O conditions. Neither rate includes
compilation, initial evaluation or draining the asynchronous HDD archive.

## Reproduction and interpretation

Use the [303M study](sparse_sequence_routing.md) recipe with
`--windows-per-update 4 --randomized-groups wide` for the new path.
`--randomized-groups reference` retains the generic selector with the same
compact scheduler. Both require wide execution and use fixed-length inputs.
The default training policy is unchanged.

The optimized run used the following command with a fresh output directory,
an SSD for staging and a separate HDD archive.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_sparse_mlm /path/to/new-run swiglu \
  --corpus training_data/byte150/fineweb.npy --attention mxfp8 --qkv vector \
  --warp-norm --execution wide --outer-scales hybrid --expert-optimizer full_split \
  --seed 843 --lr 0.00035 --windows-per-update 4 --steps 3000 --log-every 50 \
  --save-every 500 --eval-every 500 --val-batches 32 --randomized-groups wide \
  --keep-eval-checkpoints --async-checkpoint --archive-max-pending 24 \
  --checkpoint-archive /path/to/hdd/new-run
```

For the fixed profiles, activate the training environment and its Muon tuning
cache. Provide an unused output directory and the two checkpoint directories
containing `latest.pt` and `muon_tuning.json`.

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmarks/profile_sparse_sequence.sh \
  /tmp/sequence-profile training_data/byte150/fineweb.npy \
  /path/to/s2-843/swiglu /path/to/s4-843/swiglu
```

The measured environment was Torch 2.15.0+cu132 on RTX 5090. GPU 0 ran
timing, traffic and training. GPU 1 collected the multi-pass counters.
The script can run all captures sequentially on one device. Both use the
checkpoint's tuned Muon schedules. Training used the original optimizer
state throughout. Profiling loads final weights with a reset, warmed optimizer
at zero LR. The same 40 final windows give 20 possible 2× batches and ten 4×
batches. CUDA events cycle over them for 50 replays, with 15% masking and
GPU-resident inputs. Full step timing excludes input staging, validation
and saving. Nsight Systems separately traces the first ten steps. This
explains small differences between event and attributed times.

For Nsight Compute, the driver substitutes the observed repair loop count
for each conditional graph on the first batch. It checks assignments by
hash, quotas, loss and hit count against normal execution before and after
profiling. The decoder matches launch names, grids and blocks and accounts
for reordered Muon streams. Hardware percentages are weighted by kernel time
in the first normal trace. Tensor percentages denote active tensor pipe
cycles. They do not estimate useful FLOP efficiency. Multi-pass profiling
changes cache behavior. Prefer `single_read` and `single_write` to the
multi-pass `read` and `write`. All byte columns in the CSV use bytes.
Raw counter samples remain in the compressed launch files.

[2× launches](sparse_sequence_profile/s2.json.gz) · [4× launches](sparse_sequence_profile/s4.json.gz) · [Randomized before](sparse_sequence_profile/r4.json.gz) · [Randomized after](sparse_sequence_profile/f4v2.json.gz)
