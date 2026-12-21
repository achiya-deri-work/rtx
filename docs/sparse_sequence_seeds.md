# 303M sequence training across three seeds

[Kernel changes and paired GPU timings](sparse_sequence_optimizations.md) · [Per-seed measurements and validation curves](sparse_sequence_seeds.json)

The **default** uses the optimized expert backward, attention backward and projection weight gradient (P0–P2). The **fused** option also combines the expert output with the skip and next RMSNorm (P3). Comparing these two isolates P3. Comparing either with the original measures the full recipe change.

**Keep P0–P2 as the default.** It increased steady throughput by 5.6% at 2× and 6.3% at 4× relative to the original. At 2× the extra time around checkpoints erased those gains in wall time. [The checkpoint fix](#checkpoint-follow-up) recovered that time in a matched rerun. Adding P3 improved steady throughput by a further 0.9% and 1.2%. It lowered held-out loss in five of six paired comparisons while lowering accuracy in all six. Both batch sizes use the same three seeds.

## Final checkpoints

Values are the mean ± sample standard deviation across seeds 841, 842 and 843. Loss is cross-entropy in nats per masked target. The same evaluation code scores every model with per-sequence Sinkhorn on 32,351 masked targets from 420 unseen sequences.

| Batch | Recipe | Validation loss | Validation accuracy (%) | Unseen loss | Unseen accuracy (%) | Steady kTok/s | Wall kTok/s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2× | Original | 0.55072 ± 0.00497 | 83.856 ± 0.080 | 0.39739 ± 0.00151 | 88.307 ± 0.097 | 411.7 ± 8.9 | 391.4 ± 10.5 | 5.31 |
| 2× | P0–P2 | 0.54932 ± 0.00163 | 83.778 ± 0.142 | 0.39671 ± 0.00228 | 88.295 ± 0.105 | 434.7 ± 9.4 | 373.4 ± 10.7 | 5.31 |
| 2× | P0–P3 | 0.54970 ± 0.00154 | 83.770 ± 0.129 | 0.39541 ± 0.00257 | 88.226 ± 0.142 | 438.6 ± 9.4 | 382.8 ± 3.9 | 5.31 |
| 4× | Original | 0.56188 ± 0.00225 | 83.374 ± 0.006 | 0.40707 ± 0.00408 | 87.945 ± 0.129 | 482.4 ± 10.7 | 462.5 ± 9.7 | 5.62 |
| 4× | P0–P2 | 0.56017 ± 0.00358 | 83.404 ± 0.089 | 0.40731 ± 0.00346 | 87.908 ± 0.145 | 513.0 ± 9.3 | 466.5 ± 5.9 | 5.62 |
| 4× | P0–P3 | 0.56353 ± 0.00341 | 83.376 ± 0.155 | 0.40673 ± 0.00432 | 87.864 ± 0.145 | 519.2 ± 11.4 | 463.4 ± 11.9 | 5.62 |

## Matched differences

Each cell gives the change in unseen loss and the change in unseen accuracy in percentage points. Negative loss and positive accuracy favor the right-hand recipe. The final column gives the sample standard deviation of the paired changes.

| Batch | Change | Seed 841 | Seed 842 | Seed 843 | Mean | SD |
|---|---|---:|---:|---:|---:|---:|
| 2× | Original → P0–P2 | -0.00190 / -0.019 | -0.00228 / -0.003 | +0.00212 / -0.015 | -0.00069 / -0.012 | 0.00244 / 0.008 |
| 2× | P0–P2 → P0–P3 | -0.00094 / -0.053 | -0.00170 / -0.009 | -0.00127 / -0.145 | -0.00130 / -0.069 | 0.00038 / 0.069 |
| 2× | Original → P0–P3 | -0.00283 / -0.071 | -0.00398 / -0.012 | +0.00085 / -0.161 | -0.00199 / -0.081 | 0.00252 / 0.075 |
| 4× | Original → P0–P2 | -0.00019 / -0.031 | +0.00103 / -0.022 | -0.00012 / -0.059 | +0.00024 / -0.037 | 0.00069 / 0.019 |
| 4× | P0–P2 → P0–P3 | -0.00238 / -0.034 | -0.00037 / -0.046 | +0.00104 / -0.049 | -0.00057 / -0.043 | 0.00172 / 0.008 |
| 4× | Original → P0–P3 | -0.00258 / -0.065 | +0.00066 / -0.068 | +0.00091 / -0.108 | -0.00033 / -0.080 | 0.00195 / 0.024 |

## Time around checkpoints

The first 50 steps after an intermediate save were slower on average than a typical 50-step interval. The table sums the excess time over those intervals relative to each run’s own steady median. Other training excess uses the same calculation on all remaining steps. The last column is wall time outside training steps. Each value is the three-seed mean in seconds per run, except write duration, which is the mean of per-run medians.

| Batch | Recipe | Median write | Post-save excess | Other training excess | Evaluation and saves |
|---|---|---:|---:|---:|---:|
| 2× | Original | 1.21 | 2.68 | 0.21 | 8.75 |
| 2× | P0–P2 | 2.90 | 22.19 | 1.81 | 10.88 |
| 2× | P0–P3 | 2.65 | 19.44 | 0.59 | 10.52 |
| 4× | Original | 1.57 | 2.66 | 0.05 | 5.49 |
| 4× | P0–P2 | 3.02 | 10.19 | -0.10 | 7.79 |
| 4× | P0–P3 | 3.43 | 13.51 | -0.09 | 7.97 |

2× has 11 intermediate saves and 4× has five. Writes overlap training, so their durations cannot be added to the other columns. This breakdown locates the delay in the run. It cannot separate CPU serialization, SSD writes and HDD archival contention.

## Checkpoint follow-up

The training benchmark now passes the open temporary file to `torch.save` and closes it before the atomic rename. Previously it closed the fresh file, then PyTorch reopened the same path. In a 2× replay the native zip finalizer blocked Python for 3.27 seconds during a 3.1 GB save. The worst training step in that window took 3.29 seconds. With an open stream, the worst step was 47 ms. The ordinary step took 35 ms. Snapshot staging, best/latest publication, retained steps and verified HDD archival still run on the same schedule.

The table compares the P0–P2 default before and after the writer change. Each pair used its original 5090, seed, initialization, training and masking stream, Muon schedules, held-out targets and 92.16M-token budget. Both new jobs ran concurrently on separate GPUs with a shared lock for SSD writes. The originals were paired with other jobs of their own batch size. Storage load can differ across runs.

| Batch / seed | Post-save excess, s | Steady kTok/s | Wall kTok/s | Wall rate change | Wall time, s |
|---|---:|---:|---:|---:|---:|
| 2× / 841 | 24.813 → 0.080 | 423.9 → 424.9 | 362.7 → 403.5 | +11.2% | 254.1 → 228.4 |
| 4× / 842 | 14.835 → 0.041 | 523.7 → 524.0 | 460.9 → 503.8 | +9.3% | 199.9 → 182.9 |

Post-save excess uses the same 50-step calculation as above. The timer for wall throughput includes validation and final SSD publication. It ends before the independent HDD archive finishes draining. Background writes can still take several seconds, but training can run through them. Both jobs retained their 500-step cadence. The 18 retained snapshots loaded with `weights_only=True` and `mmap=True`. Both final checkpoints completed the same held-out evaluation. A separate round trip of a full original checkpoint preserved all 384 tensors byte for byte.

The fresh training trajectories differed slightly. On the common held-out set, 2× loss moved from 0.39725 to 0.39705 and accuracy from 88.189% to 88.081%. At 4× loss moved from 0.40367 to 0.40719 and accuracy from 88.068% to 87.886%. One timing rerun per batch size cannot isolate a quality effect of the writer.

[Writer measurements and per-save times](sparse_checkpoint_timing.json)

## Conditions and checks

- Each run consumed 92.16M FineWeb byte tokens at peak LR 0.00035. A sequence has 512 tokens. 2× uses 30 sequences and 6,000 updates. 4× uses 60 sequences and 3,000 updates.
- The 302,625,040-parameter model uses 60 top-4 SwiGLU experts with NVFP4 forward and MXFP8 backward. Attention and QKV use MXFP8. Expert weights receive full five-step Muon with Nesterov momentum. Other parameters use AdamW.
- Within each seed, we checked initial weights, corpus, training offsets, mask stream hashes at every shared checkpoint, optimizer settings, Muon tuning, validation set and held-out targets. All models used the unfused evaluation path. Every 500-step checkpoint was retained. The numerical audit checked 1,522 logical matrices per snapshot and the outer scale violation counts.
- We reused six original controls, both fused runs for seed 843 and the default 4× run for 843. Nine new runs filled the remaining cells. The earlier fused runs used the same restore and FP32 dW arithmetic before the sparse training schedule got a separate flag.
- Steady throughput uses median 50-step windows after startup, excluding the first interval following each save. Wall throughput includes validation and checkpointing. The two local 5090s ran concurrently and shared storage. The nine new runs serialized SSD writes and archived in the background. Seed 843 used different 5090 cards for the original and optimized 2× runs. Use the interleaved GPU measurements in the kernel report to attribute speedups.
- The three seeds share a held-out set. They measure variation from training randomness. Small differences here do not establish statistical equivalence or generalization to other model sizes.

## Individual results

| Batch | Seed | Recipe | Validation loss | Validation accuracy (%) | Unseen loss | Unseen accuracy (%) | Steady kTok/s | Training kTok/s | Wall kTok/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2× | 841 | Original | 0.55604 | 83.784 | 0.39914 | 88.207 | 406.6 | 403.2 | 388.6 |
| 2× | 841 | P0–P2 | 0.55104 | 83.645 | 0.39725 | 88.189 | 423.9 | 380.4 | 362.7 |
| 2× | 841 | P0–P3 | 0.55148 | 83.645 | 0.39631 | 88.136 | 427.8 | 395.2 | 378.5 |
| 2× | 842 | Original | 0.54993 | 83.843 | 0.39649 | 88.402 | 421.9 | 418.8 | 403.1 |
| 2× | 842 | P0–P2 | 0.54779 | 83.928 | 0.39421 | 88.399 | 439.1 | 390.3 | 373.2 |
| 2× | 842 | P0–P3 | 0.54886 | 83.762 | 0.39251 | 88.390 | 442.5 | 401.6 | 383.9 |
| 2× | 843 | Original | 0.54620 | 83.941 | 0.39655 | 88.313 | 406.5 | 397.5 | 382.6 |
| 2× | 843 | P0–P2 | 0.54912 | 83.762 | 0.39867 | 88.297 | 441.0 | 400.9 | 384.2 |
| 2× | 843 | P0–P3 | 0.54877 | 83.903 | 0.39740 | 88.152 | 445.4 | 404.2 | 386.0 |
| 4× | 841 | Original | 0.56169 | 83.370 | 0.40789 | 87.898 | 476.4 | 470.8 | 458.1 |
| 4× | 841 | P0–P2 | 0.56397 | 83.322 | 0.40770 | 87.867 | 508.4 | 486.3 | 465.9 |
| 4× | 841 | P0–P3 | 0.56572 | 83.324 | 0.40531 | 87.833 | 511.8 | 483.3 | 468.4 |
| 4× | 842 | Original | 0.55972 | 83.381 | 0.40264 | 88.090 | 494.7 | 486.9 | 473.6 |
| 4× | 842 | P0–P2 | 0.55969 | 83.392 | 0.40367 | 88.068 | 523.7 | 482.9 | 460.9 |
| 4× | 842 | P0–P3 | 0.55961 | 83.550 | 0.40330 | 88.022 | 532.2 | 496.1 | 472.0 |
| 4× | 843 | Original | 0.56422 | 83.370 | 0.41067 | 87.846 | 476.0 | 469.2 | 455.9 |
| 4× | 843 | P0–P2 | 0.55686 | 83.498 | 0.41055 | 87.787 | 506.9 | 487.6 | 472.6 |
| 4× | 843 | P0–P3 | 0.56528 | 83.254 | 0.41159 | 87.738 | 513.5 | 469.1 | 449.9 |
