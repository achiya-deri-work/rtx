# Eight-block E128 bidirectional training

[Packed inference](inference/README.md) measured eight blocks on both trained checkpoints from one through 64 sequences. NVFP4 reached 1.092–1.204× MXFP8 and used 45% fewer parameter and buffer bytes.

[Tuned training](tuned/README.md) reproduced the learning histories for all three seeds with measured schedules and reached 1.376× AdamW and 1.357× Muon plus AdamW. The original three-seed results below use fixed schedules.

[Fresh-process checkpoint verification](restart/README.md) matched all expert layouts, optimizer state and validation scores at update 105 and after another 93 steps for both optimizers.

[Protocol](protocol.md) · [Seed pairs](seeds.csv) · [Regular validation trajectories](curves.csv) · [Timing percentiles](updates.csv) · [Independent graph checks](isolated.csv)

This 330,972,432-parameter encoder doubles the depth of the [four-block E128](../README.md). Each update covers 64 sequences of 512 bytes. Both recipes use the [same learned logit policy](../../bidi_phases/pools/conditioning/README.md), prenorm RMSNorm, QK RMSNorm, FP32 RoPE and BF16 attention. MXFP8 or NVFP4 applies to QKV, O, shared SiTU and routed SiTU in both directions. The timings include gradient clipping, optimizer steps and NVFP4 expert weight publication.

## Three seeds

**NVFP4 improved held-out loss and error at matched training time in all six pairs.** It completed 2,019–2,052 updates within 0.1% of the time MXFP8 took for 1,500. All 24 timing groups cleared the 1.25× full-update target. The slowest reached 1.349×. Timing excludes the first 12 updates, validation and pauses.

Speed is the median across seeds 741–743. The validation columns show arithmetic means. Each cell gives loss in nats per masked byte and error on 630,784 targets.

| Optimizer | Speed | MXFP8 at 1,500 | NVFP4 at 1,500 | NVFP4 at equal time |
|---|---:|---:|---:|---:|
| AdamW | 1.372× | 0.25591 / 7.892% | 0.25615 / 7.885% | 0.22440 / 6.925% |
| Muon plus AdamW | 1.353× | 0.24389 / 7.582% | 0.25177 / 7.826% | 0.21970 / 6.844% |

At equal data, AdamW lost on two seeds and gained enough on seed 743 to bring mean error close to parity. Muon lost on all three seeds. Reading both sets of Muon weights through MXFP8 reduced the mean error gap from +0.243 to +0.162 percentage points. The remaining gap shows that evaluation precision explains only part of the difference. The equal-time gains include extra training data.

| Optimizer | Seed | Speed | MXFP8 error | NVFP4 at equal data | NVFP4 at equal time | NVFP4 updates |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | [741](adamw741.json) | 1.372× | 7.819% | 7.901% | 6.867% | 2,047 |
| AdamW | [742](adamw742.json) | 1.372× | 8.026% | 8.111% | 7.072% | 2,049 |
| AdamW | [743](adamw743.json) | 1.373× | 7.832% | 7.643% | 6.835% | 2,052 |
| Muon plus AdamW | [741](muon741.json) | 1.353× | 7.546% | 7.767% | 6.732% | 2,023 |
| Muon plus AdamW | [742](muon742.json) | 1.356× | 7.561% | 7.882% | 6.887% | 2,025 |
| Muon plus AdamW | [743](muon743.json) | 1.350× | 7.639% | 7.828% | 6.913% | 2,019 |

## First seed

The common endpoint is 1,500 updates or 49,152,000 input positions. The second NVFP4 endpoint continues the same run up to the measured training time of MXFP8. Each score uses the same 630,784 masked targets from a separate validation window. Timers exclude setup, the first 12 steps, validation and pauses. Extra NVFP4 updates use new training batches.

| Optimizer | Speed | MXFP8 error | NVFP4 error at equal data | NVFP4 error at equal time | NVFP4 steps | Elapsed MXFP8 → NVFP4 |
|---|---:|---:|---:|---:|---:|---:|
| [AdamW](adamw741.json) | 1.372× | 7.819% | 7.901% | 6.867% | 2,047 | 105.18 → 105.11 s |
| [Muon plus AdamW](muon741.json) | 1.353× | 7.546% | 7.767% | 6.731% | 2,023 | 109.02 → 108.96 s |

With AdamW the loss was 0.25414 for MXFP8, 0.25613 for NVFP4 at equal data and 0.22168 for NVFP4 at equal time. With Muon these values were 0.24216, 0.24998 and 0.21644. Reading the 1,500-step NVFP4 weights through MXFP8 reduced the error gaps from +0.082 to +0.040 percentage points for AdamW and from +0.220 to +0.156 for Muon.

### Where the time went

Median milliseconds per update. The phase columns measure the final replay of each 93-update window. Wall time covers all 93 updates. The medians need not add.

| Optimizer | Format | Forward | Backward | Optimizer | Wall | Input tokens/s |
|---|---|---:|---:|---:|---:|---:|
| AdamW | MXFP8 | 20.71 | 42.61 | 7.41 | 70.80 | 464k |
| | NVFP4 | 15.39 | 28.97 | 7.25 | 51.62 | 636k |
| Muon plus AdamW | MXFP8 | 19.72 | 41.50 | 11.97 | 73.26 | 447k |
| | NVFP4 | 14.62 | 27.69 | 11.80 | 54.15 | 605k |

### Memory and replay verification

Two independent training graphs plus uncaptured validation exhausted the 5090's memory on the first attempt. The paired runs reuse temporary storage on one stream. The optimizer, weights, model depth and batch remain unchanged. Separate runs with just one graph per process reproduced all 384 losses, accuracies, gradient norms and the step-384 validation score exactly for each arm.

| Optimizer | MXFP8 peak allocated | NVFP4 peak allocated | Saved |
|---|---:|---:|---:|
| AdamW | [14.19 GiB](adamw741_A.json) | [11.86 GiB](adamw741_B.json) | 2.33 GiB |
| Muon plus AdamW | [12.84 GiB](muon741_A.json) | [10.50 GiB](muon741_B.json) | 2.34 GiB |

These peaks include model setup, capture, training and 200 MiB of input buffers in the independent processes. They exclude validation and CUDA context overhead. They do not measure simultaneous residency of the two models.
