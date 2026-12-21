# Sparse byte MLM at 4× batch

The [2× and 4× training profile](sparse_sequence_profile.md) compares the
fixed sequence runs and the optimized randomized grouping experiment.

The [measurements](sparse_sequence_routing.json) cover the 303M SwiGLU model on
one RTX 5090. Every training run used seed 843, 92.16M FineWeb byte tokens,
peak LR 0.00035, full-width split Muon with Nesterov and five Newton–Schulz
steps for experts, and FP32 AdamW for the other parameters. All runs used
NVFP4 expert forward, MXFP8 backward, hybrid outer scales, MXFP8 attention,
vector QKV and warp RMSNorm.

The [fixed-length optimization](#fixed-length-sequence-optimization) below improved sequence routing to 1.62% above a fresh global control. The first study records the starting point.

## Original sustained throughput

| Batch and routing | Training kTok/s | Including saves and validation | Between saves, median kTok/s | Median ms per 30,720 tokens |
|---|---:|---:|---:|---:|
| 2× global | 393.6 | 379.0 | 402.2 | 76.38 |
| 4× previous global | 376.7 | 368.1 | 381.4 | 80.55 |
| 4× optimized global | 463.5 | 450.7 | 469.6 | 65.42 |
| 4× sequence | 459.2 | 446.2 | 465.6 | 65.97 |

The old 4× path trailed 2× by 4.3% in sustained training. The fix made
4× 23.0% faster than its previous implementation and 17.8% faster than 2×.
The measured 15.13 ms drop in median step time closely matches the 15.07 ms
saving in the separate QB test.

Training throughput divides all tokens by elapsed training intervals, including
data preparation and contention with background writes. The next column adds
validation and checkpointing through the final SSD flush. Both exclude startup,
step-zero evaluation and the asynchronous archive drain. The steady figure is
the median of 50-step intervals, excluding the first 50 updates and the first
interval after each save. The final column normalizes that median to equal work,
two 2× updates or one 4× update.

The runs used the same training GPU sequentially. Model initialization, data
offsets, masked stream hashes at every shared token count, validation targets,
optimizer settings and cached Muon schedules matched. Every 500 updates we
evaluated 32 validation windows and saved to SSD with a separate HDD archive
worker. The 2× control saved 12 times on the second SSD. Each 4× run saved six
times on the first SSD. Clock and background I/O variation remain possible.

## Why 4× used to lose to 2×

At 15,360 rows, QB used the wide column selector. At 30,720 rows it exceeded
the original 16,384 limit and fell back to 128 threads. That path scans
240 keys per lane, exceeding its 64-key register cache, and reads the column
again on each of eight radix passes. The new kernel uses 1,024 threads, keeps
30 keys per lane and selects four bytes of the FP32 key in four passes.
The extended limit is 32,768 rows for 33–64 experts. No rounding of prices
or reduction of the solver budget is involved.

Restoring the three previous routing source files isolated the old behavior
under the same training recipe. The training runs were sequential. A separate
GPU 1 test interleaved compiled QB initializers using fixed scores from the
optimized 4× checkpoint on two 30,720-token inputs. Each timing covers eight
layers with five price iterations each, averaged across the two inputs.
The order was ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps.
A used the previous narrow selector and B used the wide selector.

| QB only, per 4× update | Previous | Optimized | Saved |
|---|---:|---:|---:|
| First comparison | 16.842 ms | 1.771 ms | 15.071 ms |
| Repeat | 16.849 ms | 1.774 ms | 15.076 ms |

Both comparisons matched all initial expert IDs and loads on 16 layer inputs.
Training gradients can vary slightly across replays. Final loss differences
between selector implementations therefore include training variability.

## Routing scope and quality

The sequence experiment applies Sinkhorn independently over the 512 tokens
of each sequence. Soft expert mass is 512 × 4 / 60, about 34.13. Integer
quotas first become possible at `60 / gcd(60, 512 × 4) = 15` sequences.
Each of four independent QB and repair groups therefore assigns 512 slots
per expert. The expert GEMM still sees 2,048 slots per expert across the
full 60-sequence batch. Hard choices can still depend on other sequences
in the same group.

| Training | Validation loss | Accuracy | Unseen loss, global | Accuracy | Unseen loss, sequence | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 2× global | 0.54775 | 83.78% | 0.39766 | 88.16% | 0.39880 | 88.18% |
| 4× previous global | 0.55784 | 83.48% | 0.40147 | 88.12% | 0.40519 | 88.00% |
| 4× optimized global | 0.56314 | 83.32% | 0.40779 | 88.00% | 0.41006 | 87.87% |
| 4× sequence | 0.56095 | 83.46% | 0.41241 | 87.74% | 0.41239 | 87.70% |

Validation used the training policy on 7,680-token windows with 36,790
masked targets. The cross-evaluation used 420 unseen documents, one span
per document and 32,351 masked targets. Each pool had 15 spans, so only
the soft transport scope changed when swapping evaluation policies.

The sequence policy cost 0.94% in training throughput. Its small validation
gain reversed on unseen documents. With each model's own policy, sequence
minus optimized global was +0.00460 loss and −0.30 accuracy points.
Resampling 28 paired pools 10,000 times gave 95% intervals of +0.00070 to
+0.00847 and −0.54 to −0.06 points respectively. These intervals describe
sampling uncertainty for one pair of trained models. They do not measure
seed-to-seed variation. Keep global routing as the training default.

The 2× run had the lowest unseen loss. Even the two global 4× runs differed
by 0.00632 loss on unseen targets, more than the gap between optimized
global and sequence routing. This single seed cannot isolate a training
quality effect of the selector.

## Fixed-length sequence optimization

This repeat used the same recipe, GPU, masked stream and initialization as
the original study. The two training runs were sequential. The [timings and
counter samples](sparse_sequence_performance.json) also include two independent
processes on GPU 1 comparing the two routing policies at identical starting
weights.

| Updated 4× runs | Training kTok/s | With validation and saves | Median between saves | Unseen loss | Accuracy |
|---|---:|---:|---:|---:|---:|
| Global | 461.7 | 448.7 | 467.1 | 0.40377 | 87.98% |
| Sequence | 469.2 | 455.9 | 476.0 | 0.41067 | 87.85% |

The microbenchmark captured the full forward, backward, expert Muon and
non-expert AdamW work. Each sample ran two consecutive 30,720-token updates
with GPU-resident inputs. We restored weights, optimizer and scale state
before each sample, outside CUDA events. A was global, B was sequence.
Both trials used ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second
gaps. All eight group medians favored sequence. One trial was inside the
2% tolerance, so treat the magnitude as approximate.

| Starting weights | Capture order | Global ms per two updates | Sequence ms | Median paired speedup |
|---|---|---:|---:|---:|
| Original sequence checkpoint | AB | 123.67 | 121.10 | 1.0216× |
| Fresh global checkpoint | BA | 124.02 | 121.54 | 1.0193× |

### Where the time went

A fourth-layer probe used the trained sequence checkpoint and the same
30,720 input activations. Times are CUDA graph medians in microseconds.
Each row adds the next change to the sequence path. Hard routing includes
QB initialization and all five observed repair rounds. The separate router
forward and backward measurements include more work than these substeps.
They use an all-ones weight gradient for timing. The numerical checks use
random gradients.

| Layer probe | Sinkhorn forward | Sinkhorn backward | Hard routing | Router forward | Router backward |
|---|---:|---:|---:|---:|---:|
| Global | 79.9 | 131.0 | 553.1 | 832.8 | 326.0 |
| Original sequence | 133.1 | 133.1 | 536.3 | 851.4 | 338.0 |
| Fused proposal masking and quotas | 133.1 | 132.7 | 479.6 | 792.4 | 337.8 |
| Register-cached Sinkhorn columns | 80.0 | 98.3 | 480.3 | 741.4 | 312.2 |
| Fused QB row cutoff | 80.0 | 98.2 | 457.3 | 716.2 | 312.1 |
| Shared tie table and smaller price blocks | 80.0 | 98.2 | 436.2 | 694.9 | 311.9 |

Each sequence column pass already launched 900 blocks of 128 threads
across 60 sequences. With 170 SMs and 1,536 resident threads per SM,
the grid could fill at most 44.1% of the available thread slots at once.
The new kernel keeps the same grid and loads 16 items per lane into
registers. It writes final probabilities during the last column pass and
returns the last row gradient directly. Both changes remove whole-matrix
passes. It preserves all FP32 normalization Jacobians.

| Median forward column counters | Staged | Fixed |
|---|---:|---:|
| Registers per thread | 30 | 40 |
| Active warp occupancy | 42.3% | 38.0% |
| Global load sectors | 1,562,400 | 518,400 |
| L2 traffic, decimal MB | 62.23 | 31.69 |
| DRAM reads, decimal MB | 7.39 | 7.39 |
| Local load/store sectors | 0 | 0 |

Nsight Compute measured lower L2 and load traffic with nearly unchanged
DRAM reads. Lower occupancy coexisted with faster execution. Nsight
Systems measured the mean forward column kernel at 18.58 → 11.03 µs
and backward at 18.00 → 13.40 µs over the five iterations. Use the
unprofiled CUDA events above for throughput.

The four QB groups share a grid of 240 expert blocks. The new path fuses
price subtraction, warp cutoff selection and the column input write.
For 7,680 rows per group it uses 512 threads per price block. Repair shares
one immutable tie table across groups, checks group-specific deficits and
uses fused acceptance passes. Unsupported geometries retain the staged
transport or generic hard path. The experiment remains opt-in.

The optimized and original sequence implementations matched assignment
IDs, inverse slots, weights, log transport and its input gradient exactly
on the layer probe. The tests also compare independent groups, replay
with changed inputs, ties, gradients against FP64, and the generic path.
The two routing policies intentionally differ in their normalization
domains. These measurements establish speed for this shape and do not
establish a convergence advantage.

To repeat the paired benchmark, put the GPU benchmarking skill's
`paired_bench.py` on `PYTHONPATH`, select one idle 5090 with
`CUDA_VISIBLE_DEVICES`, then run the following in fresh processes.

```sh
python -m benchmarks.profile_sparse_sequence "$SEQ/swiglu/latest.pt" seq-first.json --order AB
python -m benchmarks.profile_sparse_sequence "$GLOBAL/swiglu/latest.pt" global-first.json --order BA
```

## Repeat

Use distinct SSD output and HDD archive directories for each run.

```sh
python -m benchmarks.train_sparse_mlm "$OUT" swiglu \
  --attention mxfp8 --qkv vector --warp-norm --execution wide \
  --outer-scales hybrid --expert-optimizer full_split \
  --seed 843 --lr 0.00035 --windows-per-update 4 --steps 3000 \
  --keep-eval-checkpoints --checkpoint-archive "$ARCHIVE" \
  --log-every 50 --save-every 500 --eval-every 500 --val-batches 32
python -m benchmarks.compare_sparse_sequence "$OUT" "$OUT/result.json" --profile-qb
```

Add `--sequence-transport` to training for the experimental routing policy.
Use `--windows-per-update 2 --steps 6000` for the smaller global control.
The optional `--profile-qb` replays both selectors on the same 4× workload.
Omit it for evaluation alone. For the full historical replay, the only
routing change required in the wide recipe at this shape is to restore the
16,384-row limit. The explicit reference trainer also changes other aspects
of execution and would confound that comparison.
