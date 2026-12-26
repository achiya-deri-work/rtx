# Does doubling the batch narrow the NVFP4 gap?

Follow-ups cover [tuned full-step throughput](speed/README.md) and [training with independent example orders](horizon/orders/README.md).

**No clear reduction at the same token count.** Doubling the batch with peak LR unchanged raised the late validation loss on all four seeds in all three recipes. The relative gradient error remained roughly constant. The error in one Muon update fell, but the larger batch also halved the number of updates.

[Means and endpoint checks](summary.csv) · [Per-seed results](seeds.csv) · [Paired effects](effects.csv) · [Learning curves](windows.csv) · [4K recipes](../mixed/protocol.md)

## Matched data

| Targets per update | Hidden linears | Late loss | Accuracy | Common BF16 loss | Peak allocated MiB |
|---:|---|---:|---:|---:|---:|
| 4,096 | MXFP8 | 0.766266 | 76.277% | 0.766109 | 2,906 |
| 4,096 | NVFP4 | 0.773651 | 76.108% | 0.771124 | 2,791 |
| 4,096 | MXFP8 V/O forward | 0.771369 | 76.160% | 0.769383 | 2,772 |
| 8,192 | MXFP8 | 0.777473 | 75.933% | 0.777279 | 5,042 |
| 8,192 | NVFP4 | 0.786951 | 75.605% | 0.783914 | 4,864 |
| 8,192 | MXFP8 V/O forward | 0.783775 | 75.706% | 0.781434 | 4,864 |

The mean NVFP4 penalty moved from +0.00739 to +0.00948. The change was +0.00209 with a paired 95% interval of [−0.00110, +0.00528]. Using MXFP8 only for V and O forward recovered 30.9% and 33.5% of the respective mean gaps. At 8K, three of four seeds improved over NVFP4. The paired interval for the change was [−0.00810, +0.00174]. Neither candidate passed either original [endpoint margin](../margins.json) at either batch. These are exploratory comparisons on reused seeds. The endpoint margins come from the original 4K controls.

The 16-block D512 TinyStories decoder uses RMS prenorm, QK norm, FP32 RoPE, BF16 causal SDPA, five-step per-head QKV Muon and AdamW on the remaining non-Muon parameters. Precision refers to the SiTU, QKV and O linears in both directions. V/O changes only those two forward projections, keeping NVFP4 backward throughout the hidden linears. The CSV labels are `mx`, `pre` and `vo` respectively.

Each of seeds 713–716 uses the same initial weights and 12.288M ordered byte targets as its archived 4K run. Merge adjacent B8 batches of length 512 into B16. Keep evaluation at B8 on the same 65,536 held-out targets. Compare 3,000 versus 1,500 updates with 10% warmup and peak LR 0.0003. This measures the practical batch change without retuning LR. It cannot isolate gradient averaging from optimizer frequency. Late scores average the final five evaluations at equal token counts. Endpoint checks use only the last evaluation. The two NVFP4 variants share rounding streams within each batch size. MXFP8 uses its own stream.

## Does the speed buy better quality?

[Paired timings](timings.csv) · [Phase medians](phases.csv) · [Equal-time estimates](fixed_time.csv) · [First loss crossings](targets.csv)

| Change | Throughput GPU 0 / 1 | Mean seconds to 0.80, control → candidate | Mean seconds to 0.78, control → candidate | Estimated final equal-time loss change |
|---|---:|---:|---:|---:|
| MXFP8 4K → 8K | 1.345× / 1.340× | 61.51 → 52.49 | 69.12 → 53.54 | −0.01652 |
| 8K MXFP8 → NVFP4 | 1.083× / 1.083× | 52.54 → 49.45 | 53.58 → 55.16 | +0.01292 |
| 8K MXFP8 → MXFP8 V/O forward | 1.073× / 1.073× | 52.50 → 49.91 | 53.55 → 53.30 | +0.00894 |

At 8K, NVFP4 and the mixed recipe reached 0.80 sooner than MXFP8 on every seed. At 0.78, NVFP4 lost on every seed and the mixed recipe won two. The last five-score mean for NVFP4 rose from 0.77607 at step 1,450 to 0.78695 at step 1,500. A first crossing can be temporary. Averaging the eleven late equal-time comparisons instead of just the final one favored NVFP4 by 0.00381 and the mixed recipe by 0.00548. All four seeds favored MXFP8 at the final equal-time comparison. Neither precision change gave a consistent time-to-quality win.

Doubling the MXFP8 batch saved 13.82–14.42 ms per 8,192 targets. One fewer Muon step accounts for about 9.22–9.57 ms of the savings. At 8K, switching from MXFP8 to NVFP4 saved another 3.14–3.22 ms. The mixed recipe retained about 88% of that throughput gain. These are complete training updates on already captured graphs.

## What changes at a fixed model state?

[Probe means](probe/summary.csv) · [Paired changes](probe/changes.csv) · [Per-seed estimates](probe/seeds.csv)

| Hidden linears | Gradient error 4K → 8K | After clipping | Muon update error |
|---|---:|---:|---:|
| MXFP8 | 9.47% → 9.48% | 9.47% → 9.46% | 9.45% → 8.17% |
| NVFP4 | 33.43% → 33.85% | 33.25% → 33.66% | 31.84% → 27.30% |
| MXFP8 V/O forward | 27.71% → 27.45% | 27.58% → 27.29% | 28.97% → 24.62% |

Relative L2 error uses a BF16 reference at the same batch size. Doubling the batch cut the absolute NVFP4 gradient error by 22.6%, while the reference norm fell by 23.5%. The relative gradient error barely changed. The BF16 update norm stayed within 0.1% on average. NVFP4 update error fell by 4.54 percentage points across seeds. This measures agreement with a single reference update. It cannot predict what happens after halving the number of updates.

Restore the four NVFP4 4K trajectories after steps 500, 1,500 and 2,800. At each state, take four disjoint pairs from the next eight **training** batches. Compare both halves and their concatenation, restoring the same model and optimizer for each trial. Each batch uses one BF16, one MXFP8 and two draws each for NVFP4 and V/O. This gives 864 complete updates. The first control update at each state must reproduce the archived next state and RNG. Measurements cover the 64 hidden Muon weight tensors. Global clipping also sees the AdamW parameters. In the probe CSVs, step zero pools all three checkpoints. Averaging two separate optimizer deltas is a diagnostic only.

## Measurement and reproduction

Time complete CUDA Graph updates with GPU-resident data, loss, gradients, clipping, both optimizers and parameter refresh. Each comparison uses ABBABAAB → BAABABBA → BAABABBA → ABBABAAB, four seconds between groups, labels reversed on the second 5090. Each of the 16 samples per arm averages three repeats of 8,192 targets. Compare updates 401–496 for B8 and 201–248 for B16. The ratio uses the reciprocal of the median of the four group latency ratios. Percentiles pool 16 observations per arm and GPU. Phase medians are per single update. The separate phase capture must reproduce 18 updates including parameters, optimizer and RNG. Check validation before and after the measured region and training aggregates after 500 or 250 updates.

For matched time, map each seed to its GPU's rate and linearly interpolate five-evaluation means. Stop when the faster arm runs out of data. The last eleven windows overlap. The first crossing of each preset loss uses the first completed five-score mean at or below that target and the arm's median timing. Blank entries indicate no crossing. These estimates exclude setup, warmup overhead, validation and data loading.

Use the [original environment and data](../protocol.md), [4K reference runs](../mixed/protocol.md) and [snapshot procedure](../step_loss/README.md). The scripts reuse verified records. Reproduce fresh in a separate checkout with the reference records and an empty batch output directory. Run the shard commands once per GPU with `i=0` and `i=1`. Use the corresponding GPU for each seed. Keep each GPU exclusive during timing.

```bash
export CUDA_VISIBLE_DEVICES="$i" OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m benchmarks.tail_batch_study --shard "$i"
python -m benchmarks.probe_tail_batch "$states" --shard "$i"
python -m benchmarks.profile_tail_batch "$((713+i))"
```

After both workers finish, run the following from the repository root.

```bash
python -m pytest -q tests/test_tail_batch_study.py
python -m benchmarks.report_tail_batch_probe
python -m benchmarks.report_tail_batch
```
