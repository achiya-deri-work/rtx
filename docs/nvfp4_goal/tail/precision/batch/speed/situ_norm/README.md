# Dense SiTU and QKV prenorm training

[Protocol and reproduction](protocol.md) · [Within-format comparison](stage.csv) · [Direct SiTU comparison](pair.csv) · [Full model](model.csv) · [Sustained training](sustained.csv)

The benchmark removes normalized BF16 input storage from both prenorms. NVFP4 SiTU already saved packed X, so its change saves forward traffic. MXFP8 previously saved a BF16 activation for the gate/up weight gradient. Its replacement reconstructs the values in registers using the residual, FP32 inverse RMS and gain. Both maintain the BF16 rounding boundary. These paths are experimental and leave package defaults unchanged.

## Full-model Muon

Each case includes forward, loss, backward, clipping, batched per-head Muon, AdamW on the remaining parameters, FP32 masters and BF16 refresh. Fullgraph compilation covers the decoder and loss with AOT backward. CUDA Graphs replay complete steps. Each row uses the same seed and training tokens across the two formats. The model is a dense byte-level causal decoder with 512-token sequences, BF16 attention and low-precision QKV, O, gate/up and down projections in both directions.

| Shape | HOME GPU | Seed | MXFP8 → NVFP4 ms | Speed | Worst group | Peak MiB MX / NV |
|---|---:|---:|---:|---:|---:|---:|
| [D512, 16 layers, 8K](model/d512-m8-0.json) | 0 | 713 | 23.22 → 19.82 | 1.171× | 1.170× | 2,706 / 2,590 |
| [D512, 16 layers, 8K](model/d512-m8-1.json) | 1 | 714 | 22.46 → 19.22 | 1.169× | 1.167× | 2,709 / 2,585 |
| [D1024, 8 layers, 32K](model/d1024-m32-0.json) | 0 | 713 | 97.32 → 74.09 | **1.313×** | 1.311× | 9,983 / 9,261 |
| [D1024, 8 layers, 32K](model/d1024-m32-1.json) | 1 | 714 | 93.70 → 71.64 | **1.308×** | 1.306× | 9,987 / 9,259 |

D1024 passed the 1.30× floor in all eight groups. D512 missed it on both boards. Holding MXFP8 fixed, GPU 1 D512 needs another 1.94 ms saved per NVFP4 step. The SiTU backward shortfall versus its isolated 1.35× target accounts for about 0.14 ms across 16 layers, assuming the isolated numbers transfer linearly. Closing that gap alone cannot solve the model-level deficit.

Relative to [QKV alone](../prenorm/README.md), D1024 GPU 0 peak allocation fell another 512 MiB for MXFP8 and 2 MiB for NVFP4. Relative to [the original fullgraph runs](../compiled.csv), the combined changes saved 1,059 MiB and 517 MiB respectively. Prior and new runs occurred separately. The paired ratios within a run are the stronger timing evidence.

## Prenorm plus SiTU

| Shape | NVFP4 forward gain vs previous | MXFP8 forward gain vs previous | NVFP4 / MXFP8 forward | Backward | F+B |
|---|---:|---:|---:|---:|---:|
| [D512, 8K](pair/d512-m8-1.json) | 1.104× | 1.018× | 1.803× | 1.290× | 1.428× |
| [D1024, 32K](pair/d1024-m32-0.json) | 1.120× | 1.029× | 1.984× | 1.639× | 1.733× |

The first two columns compare the fused implementation with the previous implementation in the same precision. The final three directly interleave both fused paths. Include the norm cost in both arms. These measurements supplement the [original per-direction coverage report](../../../../../coverage.csv) with a different timing boundary.

D512 NVFP4 backward slowed from 199.91 to 202.54 µs. Combined time still fell from 283.70 to 278.56 µs. D1024 NVFP4 saved 103.5 µs in forward with little backward change. Joint time improved in every interleaved group across both shapes and formats.

Both inputs per stage and precision matched the separate pack with identical RMSNorm reduction order for outputs, residual gradients, gain gradients, both weight gradients and RNG. Comparing to the original Inductor reduction, the maximum observed relative L2 shift was 0.146%. The 28 targeted tests also cover tiny inputs, zero rows, zero gains, outliers and packed operand bytes.

## Sustained training

The two D1024 jobs ran 512 timed updates per precision after five untimed updates. The timing samples averaged 32 steps each. A single native-precision readout used eight held-out batches after update 517. The two optimizers used different batch sizes, seeds and devices. Compare formats within each row.

| Optimizer | Targets per step | MXFP8 → NVFP4 targets/s | Speed | Worst group | Loss MX → NV | Accuracy MX → NV |
|---|---:|---:|---:|---:|---:|---:|
| [AdamW, GPU 0, seed 713](sustained/d1024-a16-0.json) | 16,384 | 383,589 → 531,401 | **1.386×** | 1.385× | 1.07160 → 1.06271 | 66.682% → 67.369% |
| [Muon, GPU 1, seed 714](sustained/d1024-m32-1.json) | 32,768 | 347,020 → 456,270 | **1.315×** | 1.314× | 0.72924 → 0.74818 | 77.273% → 76.680% |

The Muon comparison matched the [earlier partial-compile experiment](../sustained/d1024-m32-1.json) on initial weights, tokens, held-out data and RNG state. Throughput was similar to its 1.322× ratio. NVFP4 trailed MXFP8 by 0.01894 loss and 0.594 percentage points of accuracy. The AdamW ordering reversed in this seed. A single early validation cannot establish equivalent convergence or an optimizer effect.

The 1.30× full-step target is met here for the wider model. Preserve D512 and the separate per-direction misses on the scorecard. The remaining Muon quality gap warrants a matched, longer comparison before changing defaults.
