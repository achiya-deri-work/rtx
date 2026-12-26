# Independent scales for routed NVFP4 weights

[Optimizer writeback feasibility](writeback/README.md) covers the two-layout buffer cost, tile ownership and outer-scale options.

**Finer scales closed 65.5% of the AdamW fixed-token loss gap and 10.1% of the Muon gap on E128.** Both optimizers passed the predeclared mean improvement check. AdamW improved on all three seeds. Muon improved on two, with between-seed variation larger than the mean change. The Muon endpoint still misses both quality limits. Keep this as an experimental candidate.

[Interactive comparison](index.html) · [Method, probe and commands](method.md) · [Protocol](protocol.md) · [Per-seed changes](effects.csv) · [Summary and bounds](summary.csv) · [Timing and memory](speed.csv)

## Paired learning

Three seeds per optimizer used the same 165.6M decoder, 32,768 targets per update and archived controls as the [ordinary 4/6 study](../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/README.md). Only the routed SiTU weight pack changed. The new pack fits row scales for forward and column scales for input gradients. Native validation uses that recipe's forward scales.

The table gives mean held-out loss in nats per byte and accuracy over steps 2,600–3,000 or their matched training times. Each seed contributes one mean. Time matching excludes the first 100 updates, setup, logs and validation. It includes the optimizer. The largest mismatch over 30 time budgets was 0.023%.

| Optimizer | Matched by | MXFP8 | Square NVFP4 | Directional NVFP4 |
|---|---|---:|---:|---:|
| Muon | Tokens | 0.576711 / 81.560% | 0.584976 / 81.322% | 0.584143 / 81.347% |
| AdamW | Tokens | 0.620466 / 80.267% | 0.625566 / 80.117% | 0.622223 / 80.234% |
| Muon | GPU time | 0.576711 / 81.560% | 0.562258 / 82.013% | 0.561269 / 82.020% |
| AdamW | GPU time | 0.620466 / 80.267% | 0.597518 / 80.938% | 0.594907 / 81.033% |

On common BF16 readout, mean fixed-token loss also improved, by 0.000576 with Muon and 0.003169 with AdamW. Thus changing the inference arithmetic alone cannot explain the observed gains. At the separate 3,000-step endpoint the Muon paired one-sided 95% bounds were +0.01017 loss and −0.3266 accuracy points, against limits of +0.00966 and −0.2942. Both NVFP4 arms passed AdamW limits. Three seeds do not establish a general effect.

## Throughput

The mean sustained ratios against the archived MXFP8 runs were 1.317× for Muon and 1.346× for AdamW. All 174 measured 100-step windows cleared 1.30×. Maximum replay allocation was 3.54 and 4.21 GiB respectively, including data and evaluation parameters. The [subsequent interleaved measurement](paired/README.md) found less than 1% difference relative to ordinary NVFP4 on seed 711 and confirmed the 1.30× goal against MXFP8 on two other seeds, including validation and logging. These runs use the earlier training schedule, separate from the [fused router measurement](../price_layout/library/README.md).

At the first extra [time observation](crossings.csv) all six runs already matched or exceeded both corresponding MXFP8 endpoint metrics. They retained that lead at every later observation. This establishes a match with about 13.8% less measured training GPU time. The exact crossing between observations is unknown.
