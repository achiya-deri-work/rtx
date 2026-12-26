# Tuned bidirectional encoder training

[Interactive scorecard](index.html) · [Three-seed summaries](summary.csv) · [Individual pairs](seeds.csv) · [Timings and memory](updates.csv)

**All 72 timing groups cleared 1.25× on both wall and GPU clocks.** At equal training time NVFP4 had lower validation loss and error in all 18 comparisons. It spent 99.90–99.95% of the corresponding MXFP8 budget. The benefit comes from completing more updates on additional training bytes.

At **1,500 updates each**, NVFP4 had higher loss in 15 of 18 pairs, including every Muon pair. The same-data loss gap with Muon persisted even when reading the trained weights through MXFP8. It averaged +0.00944 for D512, +0.01153 for D1024 and +0.00528 for E128 under that common readout. These measurements establish a throughput advantage at this horizon. Equal-data quality remains open.

| Encoder | Optimizer | Speedup | Min group | Δ loss, same data | Δ error, pp | Δ loss, same time | Δ error, pp |
|---|---|---:|---:|---:|---:|---:|---:|
| D512 | AdamW | 1.3595× | 1.3580× | +0.00672 | +0.157 | -0.09710 | -2.975 |
| D512 | Muon + AdamW | 1.2548× | 1.2516× | +0.01303 | +0.561 | -0.08614 | -2.291 |
| D1024 | AdamW | 1.4711× | 1.4695× | +0.00773 | +0.032 | -0.11704 | -3.396 |
| D1024 | Muon + AdamW | 1.2799× | 1.2757× | +0.01423 | +0.362 | -0.05975 | -1.710 |
| E128 | AdamW | 1.3759× | 1.3717× | +0.00024 | -0.008 | -0.03196 | -0.978 |
| E128 | Muon + AdamW | 1.3566× | 1.3519× | +0.00788 | +0.243 | -0.02479 | -0.759 |

Speedups are medians across seeds. The minimum covers all 12 groups per row. Both error columns use the budget of the preceding loss column. Negative validation deltas favor NVFP4.

[Startup and cache reuse](deployment/README.md) change the result for short jobs. With RTX schedules loaded in a fresh process, the 1,500-update ratio including setup was 0.86–0.87× for D512, 1.05–1.09× for D1024 and 1.17–1.18× for E128. The opt-in grouped writer fallback avoids a separate 106–114 second search.

## What limits D512 with Muon

D512 with Muon cleared 1.25× in all 12 wall-time groups, with a minimum of 1.25162×. That is only about 0.13% above the target. Treat this result as sensitive to timing conditions.

| D512 with Muon | MXFP8 ms | NVFP4 ms | Time saved per update |
|---|---:|---:|---:|
| Forward | 1.603 | 1.098 | 0.505 |
| Backward | 4.050 | 2.907 | 1.142 |
| Optimizer | 2.489 | 2.518 | −0.029 |
| Full update | 8.169 | 6.513 | 1.656 |

The optimizer takes about 39% of the NVFP4 update. The combined forward and backward times improve by about 1.41×. The optimizer consumes much the same time under either precision, which brings the full-update speedup down to 1.255×. These are medians of seed medians, so phase differences need not add to the wall-time difference. The optimizer recipe stays fixed.

## What was compared

| Model | Parameters | Blocks | Width | SiTU hidden | Batch × length | Validation targets |
|---|---:|---:|---:|---|---:|---:|
| [D512](../masked_dense/stack/README.md) | 18.2M | 6 | 512 | 1,280 | 16 × 512 | 19,712 |
| [D1024](../masked_dense/stack1024/README.md) | 96.8M | 8 | 1,024 | 2,560 | 16 × 512 | 19,712 |
| [E128](../masked_e128/depth8/tuned/README.md) | 331M | 8 | 768 | 512 shared and 128 per expert, top 4 | 64 × 512 | 630,784 |

Each comparison changes QKV, O and SiTU forward and backward from MXFP8 to NVFP4. Attention itself stays bidirectional BF16. The controls include RMS prenorm, QK RMSNorm, FP32 RoPE tables and 64-wide heads throughout. E128 fixes per-sequence Sinkhorn and four quota and repair pools. AdamW runs on HOME RTX 5090 GPU 0. Muon with AdamW runs on GPU 1. Compare precisions within a row. Board differences confound optimizer speed comparisons.

The tuned runs replay the original experiments on TinyStories masked bytes. For each architecture and seed, both optimizers use identical initialization and masked input bytes. Validation stays fixed across seeds. The reports check every paired update's loss, accuracy and gradient norm against the earlier schedule for the same precision. These are repeat measurements of the same three seeds, so combining them with the earlier studies would double-count the evidence.

## How to read the timing

- Each arm trains for 1,500 updates. The first 12 are warmup. The remaining 1,488 use 16 windows of 93 updates per arm. The four groups run ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Seed and optimizer determine which precision goes first.
- Each group compares the median MXFP8 and NVFP4 time per update. The seed speedup is the reciprocal of the median NVFP4 to MXFP8 ratio. Model results use the median across seeds. Count each group against 1.25× using unrounded wall time. GPU-event counts are separate.
- Wall time includes forward, backward, gradient clipping, optimizer work, graph submission and metric readback. It excludes initialization, compilation, tuning, validation, deliberate gaps and checkpoint I/O. Throughput uses the mean across windows. Phase timings sample the last replay in each window. Resident memory is incremental allocated memory at setup. The timing file lists setup peaks and additional window allocations separately. Graph setup order affects the incremental allocation. These numbers cannot predict standalone peak VRAM.
- NVFP4 continues with the next masked bytes until its cumulative training time approaches MXFP8's 1,488 measured updates. A controller uses elapsed time and completed steps, with at most 93 more updates per decision. It never reads validation scores. Only measured endpoints spending 99.5–100% of the budget count. No interpolation is used.
- Dense seed 741 takes its first 1,500 updates and timings from the existing tuned runs. A fresh process restores the saved model, optimizer, replay counter and CUDA RNG. It checks the restored state, training history and validation against the archive before consuming new data. These continuation times span two sessions. For each dense seed the update 1,500 CUDA RNG digests must match across optimizers. Dense seeds 742 and 743 continue directly in the same process. E128 uses the paired runs and live continuations in the linked study, including the previous tuned seed 742.
- The dense continuation uses the same 16 validation batches as its paired run. E128 uses a second 128-batch holdout for the reported endpoints. Compare within a model. Error changes are percentage points and loss changes are nats per masked byte. Each is NVFP4 minus MXFP8, averaged across paired seeds. The common readout runs the NVFP4-trained parameters in the MXFP8 model at update 1,500.

## Rebuild

From the repository root, use the [HOME environment](../masked_e128/depth8/protocol.md). The archived reports require no GPU or checkpoint. Supplying the original token file additionally verifies the input and holdout hashes.

```bash
export PYTHONPATH="$PWD"
python -P -m benchmarks.report_tuned_e128
python -P -m benchmarks.report_tuned_encoders
python -P -m pytest -q tests/test_tuned_encoders.py tests/test_tuned_e128.py
```

For fresh captures, follow the linked model instructions first. Keep the dense training and restart work directories under a new `$work` with names `active0`, `active1`, `wide0` and `wide1`. Save their two audited reports under `$work/stack` and `$work/stack1024` and the E128 report under `$work/e128`. Preserve the tuning journals and 1,500-step dense checkpoints. The scripts enforce the original boards, task, recipe and training histories. Run once per board with `i` set to 0 or 1.

```bash
export CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
opt=adamw
if [ "$i" = 1 ]; then opt=muon; fi
python -P -m benchmarks.compare_dense_tuned_seeds "$opt" "$work/active$i" --width 512
python -P -m benchmarks.compare_dense_tuned_seeds "$opt" "$work/wide$i" --width 1024
```

After both boards finish, collect the new measurements separately.

```bash
python -P -m benchmarks.report_tuned_encoders --inputs "$work" --anchors "$work" \
    --e128 "$work/e128" --folder "$work/report" \
    --corpus training_data/tinystories-train-00000.byte_tokens.npy
```
