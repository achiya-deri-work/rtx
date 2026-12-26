# E128 training with neighboring projection scales

[Validation curves](index.html) · [Protocol](protocol.md) · [Three-seed estimates](summary.csv) · [Within-seed changes](effects.csv) · [Every measurement](points.csv)

**Keep ordinary 4/6.** Testing extra scales in QKV and O reduced the mean late fixed-token gap to MXFP8 by 20.7% with AdamW and 2.7% with Muon. At matched GPU time, the change slightly worsened mean common-BF16 loss for both optimizers. That misses the [prespecified criterion](protocol.md). The differences are small relative to the variation across seeds. Both NVFP4 recipes beat MXFP8 on loss and accuracy at every late time comparison.

## Held-out quality

Read these as means over seeds 711–713, with each seed averaged over five late validation readings. The MXFP8 loss is 0.57671 with Muon and 0.62047 with AdamW. Accuracy changes are percentage points relative to MXFP8. The last column compares neighbors directly with 4/6 using the same common BF16 readout.

| Optimizer | Budget | Loss 4/6 → neighbors | Accuracy Δ 4/6 → neighbors | BF16 loss change from 4/6 |
|---|---|---:|---:|---:|
| Muon | Tokens | 0.58498 → 0.58475 | −0.238 → −0.234 | −0.00009 |
| Muon | Time | 0.56323 → 0.56305 | +0.412 → +0.420 | +0.00002 |
| AdamW | Tokens | 0.62557 → 0.62451 | −0.149 → −0.093 | −0.00091 |
| AdamW | Time | 0.59815 → 0.59805 | +0.645 → +0.662 | +0.00008 |

With Muon only one of three seeds improved late native loss at fixed tokens. With AdamW all three improved. At matched time, differences from 4/6 were −0.00018 and −0.00010 native loss, respectively. [Direct comparisons](change.csv) include standard deviations and seed win counts. The largest time mismatch across the 60 matched observations was below 0.0221%. The improvement over MXFP8 was present at all 60 observations in native and common BF16 evaluation, on both metrics. [Time to match both endpoint metrics](crossings.csv) improved by 10.3–13.8% for both NVFP4 recipes, measured at sampled validation points.

The following test covers only update 3,000, with the original [Muon](muon/margins.json) and [AdamW](adamw/margins.json) margins frozen from three MXFP8 controls per optimizer. Each entry compares the paired one-sided 95% bound with its allowed limit. Both tests must pass.

| Optimizer | Scales | Loss upper / maximum | Accuracy lower / minimum (pp) | Result |
|---|---|---:|---:|---|
| Muon | 4/6 | +0.01112 / +0.00966 | −0.367 / −0.294 | Miss |
| Muon | Neighbors | +0.01131 / +0.00966 | −0.335 / −0.294 | Miss |
| AdamW | 4/6 | +0.00701 / +0.01708 | −0.211 / −0.480 | Pass |
| AdamW | Neighbors | +0.00830 / +0.01708 | −0.220 / −0.480 | Pass |

## Sustained training

[Per-run timings, clipping and memory](performance.csv) · [Paired 100-update windows](sustained.csv) · [Late scores](late.csv) · [Leave-one-checkpoint-out analysis](sensitivity.csv)

| Optimizer | Recipe | Targets/s | Mean × MXFP8 | Windows ≥1.30× | Peak allocated MiB | Gradients clipped |
|---|---|---:|---:|---:|---:|---:|
| Muon | MXFP8 | 841,942 | 1.000 | — | 4,452 | 14.88% |
| Muon | NVFP4 4/6 | 1,089,538 | 1.294 | 12/87 | 4,073 | 12.97% |
| Muon | NVFP4 neighbors | 1,087,568 | 1.292 | 2/87 | 3,623 | 13.43% |
| AdamW | MXFP8 | 897,244 | 1.000 | — | 5,144 | 0.01% |
| AdamW | NVFP4 4/6 | 1,186,226 | 1.322 | 86/87 | 4,763 | 0.03% |
| AdamW | NVFP4 neighbors | 1,182,874 | 1.318 | 86/87 | 4,317 | 0.03% |

The mean ratio averages each seed's paired speed. Windows are the 29 nonoverlapping 100-update intervals per seed after warmup. The 12 controls reproduced their corresponding earlier 3,000-step training histories exactly. The compiled neighboring-scale passes counted four new calls for each projection role per seed. All runs had finite recorded metrics and final optimizer state.

These measurements come from sequential training runs. The peak column is the mean of process-wide PyTorch allocation peaks during replay, including resident data and the common evaluation model. Controls ran in one process per optimizer. Neighbors ran in a fresh process. Graph pools, allocator history and resident allocations differ. The apparent 447–450 MiB drop does not establish a memory saving from the scale algorithm. Setup including compilation averaged 11.6–15.8 seconds depending on the arm.

## Interleaved scale comparison

[All block medians](paired.csv) · [Muon record](paired_muon.json) · [AdamW record](paired_adamw.json)

Both arms train in NVFP4. Each reproduced its own first 524 training loss, accuracy and gradient norm readings from seed 711 exactly. The generator states matched between the two arms at five checks. A measurement averages 32 complete updates. There are 16 observations per recipe. Alternate ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Reverse the order on GPU 1. Each phase timer samples the final update in each block.

| Optimizer | Median update 4/6 → neighbors | Time change | Four-group range |
|---|---:|---:|---:|
| Muon | 30.386 → 30.315 ms | −0.23% | −0.34% to +0.12% |
| AdamW | 27.835 → 27.857 ms | +0.08% | −0.13% to +0.40% |

The time change has opposite signs on the two cards, and each card has groups on both sides of zero. The [sustained measurements](sustained.csv) also put the difference below half a percent. There is no consistent throughput benefit.

## Intervention

The control rounds each block's maximum divided by 6 and by 4 to positive normal finite E4M3 scales, with fixed outer factors of 1/128 for X and 1/1024 for W. It tries both E2M1 encodings and keeps the lower squared error. The candidate also tests the scale code immediately below and above each choice. All trials encode the same 16 inputs. Strict improvement is required to replace the current winner. [The CuTe packer](../../../../../../../../../../../benchmarks/situ_neighbors.py) keeps the comparison in registers in the existing pack. The number of GEMMs and activation reads stays the same.

Apply the new scale selection to X and W in QKV and attention output projections, in every block. Retain the stochastic MS-EDEN backward rule, including the original saved BF16 inputs. The forward change affects the values used by inverse RoPE and QK norm in backward. Shared and routed SiTU, FP32 rotary tables, RMS prenorm, QK norm, BF16 causal attention and the optimizer are unchanged. The MXFP8 arm uses MXFP8 in both directions for the same linears and SiTU layers.

## Projection check

[Raw draws and timing samples](probe.json) · [Averages](probe.csv)

| Metric | 4/6 | With neighbors |
|---|---:|---:|
| QKV relative L2 error | 12.295% | 11.489% |
| O relative L2 error | 12.302% | 11.494% |
| QKV aligned gain | 0.99413 | 0.98834 |
| O aligned gain | 0.99413 | 0.98828 |
| QKV through rotary plus O forward | 289.25 µs | 289.86 µs |

For three synthetic draws at 32,768 tokens, compare raw projection outputs against FP32 products of the same BF16 operands with TF32 disabled. Aligned gain is the inner product with the reference divided by the squared reference norm. Both products have about 6.6% less relative error with neighbors, but also attenuate the signal more. The timing includes QK RMSNorm and rotary, with a separate input for O. It excludes attention and backward. Each sample averages 32 graph replays. The four group changes in time are −0.01%, +0.38%, +0.06% and +1.08%.

## Controls and scope

Use the [four-block D768 decoder](../../learning/protocol.md) with 165,584,904 parameters, 128 routed H128 experts per layer, top four, a shared H512 branch and 64 causal sequences of 512 targets per step. Muon uses the [corrected per-layer norm reductions](../README.md) on GPU 1. AdamW alone runs on GPU 0. Compare recipes within each optimizer. Seeds 711–713 have paired initializations and data orders. Native validation uses each recipe's arithmetic. The common BF16 model copies the learned weights and recomputes dispatch with FP32 routing. Its results include any change in routing.

One fixed-data run consumes 98,304,000 targets. Match the five MXFP8 budgets at updates 2,600 through 3,000 separately within each seed. Timing begins after 100 updates and excludes compilation, logging and validation. Equal time lets NVFP4 see more tokens. Three training seeds are the independent units. The five readings from a single run are correlated.

## Reproduce

Use the [control environment](../../../protocol.md) and the same HOME devices, PyTorch 2.15.0+cu132 and CuTe DSL 4.9.0. Set OUT to a fresh directory. Run each optimizer on its assigned card. Complete controls before the candidate and keep each card exclusive during measurement.

```bash
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m benchmarks.train_situ_neighbors "$opt" controls --out "$OUT"
python -m benchmarks.train_situ_neighbors "$opt" candidate --out "$OUT"
python -m benchmarks.compare_situ_neighbors "$opt" --root "$OUT"
```

Run the projection check on GPU 0 and regenerate the report after both cohorts finish.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_neighbors "$OUT/probe.json"
python -m benchmarks.plot_situ_neighbors --out "$OUT"
```
