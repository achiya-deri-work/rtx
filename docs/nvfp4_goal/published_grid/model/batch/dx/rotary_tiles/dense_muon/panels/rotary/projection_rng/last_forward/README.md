# E128 with MXFP8 forward in the last attention block

[Validation curves](index.html) · [Protocol](protocol.md) · [All held-out readings](points.csv) · [Paired effects](effects.csv) · [Training and validation precision](cross.csv)

**Keep full NVFP4 for Muon.** The mixed run took slightly longer and missed both fixed-token quality limits. Under common BF16 evaluation its mean late loss worsened on every seed at both budgets. AdamW benefited on average, but the largest change came from seed 712. Both NVFP4 recipes already beat MXFP8 on time to held-out quality.

## What changed

The 165.6M-parameter model has four D768 decoder blocks. Each block has twelve 64-wide heads, 128 routed SiTU experts of width 128, four routes per token and a shared branch of width 512. Each update processes 64 sequences of 512 targets. RMS prenorm, QK norm, FP32 RoPE and causal BF16 attention stay fixed.

- **MXFP8** uses MXFP8 for both directions of QKV, O, routed and shared SiTU.
- **NVFP4** uses 4/6 forward and stochastic MS-EDEN backward for the same products, with the [inline draws](../README.md).
- **Mixed** starts from that NVFP4 recipe and uses MXFP8 for just the last block's QKV and O forward. Both projection adjoints retain NVFP4. Inverse RoPE and QK norm backward use the actual forward activations.

We reused the [MXFP8 controls](../../neighbors/README.md) and the [NVFP4 training histories](../README.md). Each optimizer uses seeds 711–713 and its original 5090. The control and candidate within a seed share initialization, training windows, validation tokens and optimizer. The first seed uses corpus order, the others shuffle the same windows. All runs see 98,304,000 targets at step 3,000. Validation reuses 524,288 held-out targets. Treat seeds as the replication unit. The five late readings per seed are correlated.

## Validation

[Summary and one-sided bounds](summary.csv) · [Per-seed changes](effects.csv) · [Mean changes](change.csv) · [Late readings](late.csv) · [Leave-one-out checks](sensitivity.csv)

Loss is in nats per byte. Entries average steps 2,600–3,000 at 100-update intervals, then the three seeds. The accuracy column is the mixed run minus MXFP8 in percentage points. The final column compares the two NVFP4 training recipes after switching **both** evaluations to BF16, including FP32 router arithmetic. This removes evaluation precision differences but also changes dispatch.

| Optimizer | Budget | MXFP8 loss | NVFP4 loss | Mixed loss | Mixed accuracy | Δ vs MXFP8 | BF16 loss Δ vs NVFP4 |
|---|---|---:|---:|---:|---:|---:|---:|
| Muon | Targets | 0.57671 | 0.58498 | 0.58527 | 81.318% | −0.242 | +0.00113 |
| Muon | GPU time | 0.57671 | 0.56226 | 0.56217 | 81.999% | +0.439 | +0.00050 |
| AdamW | Targets | 0.62047 | 0.62557 | 0.62417 | 80.173% | −0.094 | −0.00080 |
| AdamW | GPU time | 0.62047 | 0.59752 | 0.59603 | 80.995% | +0.728 | −0.00085 |

The mixed AdamW recipe closed 27.4% of the average late fixed-token loss gap. Native changes from NVFP4 were −0.00067, −0.00376 and +0.00023. AdamW improved mean native loss at equal GPU time on all three seeds and common BF16 loss on two. Muon changes at fixed data were −0.00014, +0.00057 and +0.00047. Each paired comparison has only three seeds.

[Leaving out one seed at a time](by_seed.csv) keeps the sign of the fixed-data native effect for both optimizers. Removing seed 712 reduces the AdamW gain from 0.00140 to 0.00022. On the common BF16 readout this omission turns the AdamW improvement into a loss increase of 0.00040 at matched data and 0.00020 at matched GPU time. The result is too sensitive to recommend changing the AdamW default.

For the endpoint test use update 3,000 alone. Each optimizer's limits were frozen from the sample standard deviations of its three MXFP8 controls. Both one-sided 95% bounds must pass. The mixed Muon accuracy bound misses by 0.00116 percentage points. Its loss bound also misses. The same decision holds with ordinary NVFP4 for each optimizer.

| Optimizer | Mixed loss upper bound / maximum | Accuracy lower bound / minimum (pp) | Result |
|---|---:|---:|---|
| Muon | +0.01029 / +0.00966 | −0.29538 / −0.29422 | Miss |
| AdamW | +0.00507 / +0.01708 | −0.14688 / −0.47989 | Pass |

At the final MXFP8 time budget the mixed models reached 3,884–3,903 updates with Muon and 3,977–3,988 with AdamW. Across the 30 late time comparisons, mixed improved loss and accuracy in every case under native and common BF16 evaluation. Budget mismatch stayed below 0.022%. The [first sampled match to both native MXFP8 endpoint metrics](crossings.csv) that held through the remaining readings saved 10.3–13.8% of GPU time. This measure depends on validation cadence.

## Complete updates

[Training performance and clipping](performance.csv) · [Sustained speed per seed](sustained.csv) · [Interleaved timing](paired.csv)

Throughput covers 2,900 updates after 100 warmups. Timings include the optimizer and weight refresh. Compilation, validation and logging are outside the measured interval. The 87 windows per row are 29 consecutive groups of 100 updates per seed. Allocation peaks include the held-out model and resident tokens. Setup includes compilation and capture with local caches.

| Optimizer | Recipe | Targets/s | vs MXFP8 | Windows ≥1.30× | Peak MiB | Setup s | Clipped |
|---|---|---:|---:|---:|---:|---:|---:|
| Muon | MXFP8 | 841,942 | 1.000× | — | 4,452 | 12.2 | 14.88% |
| Muon | NVFP4 | 1,105,537 | 1.313× | 86/87 | 3,624 | 15.7 | 12.97% |
| Muon | Mixed | 1,100,135 | 1.307× | 81/87 | 3,649 | 16.1 | 13.20% |
| AdamW | MXFP8 | 897,244 | 1.000× | — | 5,144 | 11.6 | 0.01% |
| AdamW | NVFP4 | 1,206,475 | 1.345× | 87/87 | 4,315 | 14.8 | 0.03% |
| AdamW | Mixed | 1,202,020 | 1.340× | 87/87 | 4,340 | 15.3 | 0.06% |

## Paired timings

We replayed seed 711 with both models resident on each card. Each observation averages 32 steps. Each arm has 16 observations over four balanced groups separated by four seconds. GPU 1 reverses the order. The reported ratio divides the two median block times. Phase medians sample the last replay of each block. The comparison against MXFP8 gave the following results.

| Optimizer | MXFP8 ms | Mixed ms | Mixed speed | Group range | Groups ≥1.30× |
|---|---:|---:|---:|---:|---:|
| [Muon](pair_mx_muon.json) | 39.075 | 30.109 | 1.298× | 1.297–1.303× | 1/4 |
| [AdamW](pair_mx_adamw.json) | 36.729 | 27.441 | 1.338× | 1.339–1.340× | 4/4 |

Muon cleared 1.30× in the overall sustained measurement, with a small miss here. The pooled median ratio can fall outside the range of individual group ratios because the two per-arm medians need not come from the same group.

Directly against inline NVFP4, the [Muon comparison](pair_inline_muon.json) went from 29.945 to 30.088 ms, about 0.48% slower. All four groups agreed. [AdamW](pair_inline_adamw.json) went from 27.356 to 27.401 ms with one group favoring the mixed model. These differences are small.

The initial exporter kept the timing history by reference while running the weight exchange. Its final 524-step check rejected a list that had grown to 3,000 entries. The [Muon](cross_muon.json) and [AdamW](cross_adamw.json) exchange readings, first group ratios and original validation checks were recovered from the logs. Both histories were checked at each exchange through 3,000 before logging. We repeated only the direct timings with a fixed snapshot and verified all 524 training triplets for each arm and all five original validation checks. Both sets of group ratios are in the records. Use the default commands below to regenerate both stages together.

## Does the benefit survive the same evaluation arithmetic?

The [weight exchange](cross.csv) holds each model fixed and changes just the final attention forward for evaluation. These are seed 711 means over the same five late validation windows. Both models retained their own routing weights and projection parameters. Routing decisions downstream could respond to the change in arithmetic.

| Optimizer | Trained with | NVFP4 evaluation | Mixed evaluation | Change in loss |
|---|---|---:|---:|---:|
| Muon | NVFP4 | 0.597346 | 0.596673 | −0.000673 |
| Muon | Mixed | 0.598013 | 0.597205 | −0.000807 |
| AdamW | NVFP4 | 0.644859 | 0.644267 | −0.000592 |
| AdamW | Mixed | 0.644667 | 0.644192 | −0.000475 |

With Muon the mixed weights scored worse under either common evaluation. Holding the NVFP4-trained weights fixed, changing just the readout gained 0.000673. Holding that mixed readout fixed, changing the training recipe gave back 0.000533. That accounts for the small native advantage on seed 711. With AdamW, 0.000592 of the 0.000667 improvement came from the readout in that same order. The other two seeds have common BF16 evaluations only. These numbers support a separate evaluation-only test on trained checkpoints. They do not establish an inference speedup.

## Reproduction

Use the [original environment and data](../../neighbors/protocol.md). Set OUT to a fresh working directory. Run each optimizer on its designated HOME card. The reporting command reads both directories and the archived controls. The corpus is required for the independent order audit.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
python -m pytest -q tests/test_situ_last_forward.py tests/test_situ_last_report.py
# Use opt=muon with GPU 1 and opt=adamw with GPU 0.
python -m benchmarks.train_situ_last_forward "$opt" --out "$OUT"
python -m benchmarks.compare_situ_last_forward "$opt" mx --out "$OUT"
python -m benchmarks.compare_situ_last_forward "$opt" inline --out "$OUT"
# After both finish
python -m benchmarks.report_situ_last_forward --out "$OUT"
```

The GPU test feeds identical saved tensors and upstream gradients through the original NVFP4 adjoints. Replays verify each path against its own 524-step history. The additional seed-711 evaluation exchanges the two models' weights and nonpersistent buffers in place between validation calls, restores both models and checks their native scores again. The extra updates and evaluation-only checks are excluded from the interleaved timings.
