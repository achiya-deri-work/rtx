# Historical whole-training speed on the RTX 5070 Laptop

**Snapshot through source `8033ca69e6bef67a`, November 30, 2026.** All 25 workloads had a six-block comparison against both external references by this release. Six workloads were measured on this exact source. Four passed at 1.20× and two fell short. For the other 19, the latest direct measurement came from an older RTX source and each won zero of six blocks. Those historical results guide prioritization. The release scorer requires evidence for the selected implementation. [Release scorecard](fa4_ordinary_training_goal.md) · [Qualification rules](fa4_release_scoring.md)

Each row uses one receipt for the complete public BF16 training graph, including forward and all three input gradients. Within each block the speed ratio is `min(forced Torch FA2 time, pinned FA4 time) / RTX time`. All three backends used the same seeded inputs on Torch 2.15.0+cu132. The receipts verify native FA2 kernel symbols and compare outputs and gradients with FP32 attention. The fifth-best ratio is the decisive block for five wins out of six. The reference counts show which backend set the comparison time. Ratios are rounded after scoring.

| Workload | Median | Fifth best | Wins / 6 | Faster reference, FA2 / FA4 blocks | Receipt |
|---|---:|---:|---:|---:|---|
| `dense_mha64` | 1.343× | 1.305× | 6/6 | 0/6 | [bidirectional loops](fa4_ordinary_5070/release_bidi_loops_training.json) |
| `dense_gqa128_long` | 0.995× | 0.973× | 0/6 | 0/6 | [smoke](fa4_ordinary_5070/medium_smoke.json) |
| `packed_detector64` | 1.318× | 1.311× | 6/6 | 0/6 | [bidirectional loops](fa4_ordinary_5070/release_bidi_loops_training.json) |
| `packed_gqa128` | 1.449× | 1.440× | 6/6 | 0/6 | [bidirectional loops](fa4_ordinary_5070/release_bidi_loops_training.json) |
| `packed_gqa128_fallback` | 1.264× | 1.238× | 6/6 | 1/5 | [bidirectional loops](fa4_ordinary_5070/release_bidi_loops_training.json) |
| `b16_2k_bidi_mha64` | 0.990× | 0.920× | 0/6 | 2/4 | [original ordinary](fa4_packed16_5070.json) |
| `b16_2k_bidi_mha128` | 1.012× | 1.005× | 0/6 | 0/6 | [bidirectional loops](fa4_ordinary_5070/release_bidi_loops_training.json) |
| `b16_2k_bidi_gqa64` | 0.992× | 0.973× | 0/6 | 0/6 | [original ordinary](fa4_packed16_5070.json) |
| `b16_2k_bidi_gqa128` | 1.035× | 1.008× | 0/6 | 2/4 | [bidirectional loops](fa4_ordinary_5070/release_bidi_loops_training.json) |
| `b16_2k_causal_mha64` | 1.006× | 0.985× | 0/6 | 2/4 | [medium packed](fa4_ordinary_5070/medium_packed.json) |
| `b16_2k_causal_mha128` | 0.986× | 0.948× | 0/6 | 2/4 | [causal stripe](fa4_ordinary_5070/release_medium_stripe_changed.json) |
| `b16_2k_causal_gqa64` | 1.046× | 1.038× | 0/6 | 1/5 | [medium packed](fa4_ordinary_5070/medium_packed.json) |
| `b16_2k_causal_gqa128` | 1.056× | 1.021× | 0/6 | 2/4 | [causal per-head](fa4_ordinary_5070/release_per_head_training.json) |
| `b16_4k_bidi_mha128` | 1.001× | 0.998× | 0/6 | 0/6 | [sustained 4K](fa4_ordinary_5070/sustained_clocks.tar.gz) |
| `b16_4k_bidi_gqa64` | 1.000× | 0.984× | 0/6 | 0/6 | [original long](fa4_packed16_5070.json) |
| `b16_4k_causal_mha64` | 0.992× | 0.988× | 0/6 | 6/0 | [original long](fa4_packed16_5070.json) |
| `b16_4k_causal_gqa128` | 1.006× | 0.993× | 0/6 | 0/6 | [original long](fa4_packed16_5070.json) |
| `b16_8k_bidi_mha64` | 1.000× | 0.994× | 0/6 | 1/5 | [original ordinary](fa4_packed16_5070.json) |
| `b16_8k_bidi_mha128` | 0.999× | 0.978× | 0/6 | 2/4 | [original ordinary](fa4_packed16_5070.json) |
| `b16_8k_bidi_gqa64` | 1.000× | 0.998× | 0/6 | 0/6 | [original ordinary](fa4_packed16_5070.json) |
| `b16_8k_bidi_gqa128` | 1.001× | 1.000× | 0/6 | 0/6 | [original ordinary](fa4_packed16_5070.json) |
| `b16_8k_causal_mha64` | 1.000× | 1.000× | 0/6 | 1/5 | [original ordinary](fa4_packed16_5070.json) |
| `b16_8k_causal_mha128` | 1.000× | 0.996× | 0/6 | 0/6 | [original ordinary](fa4_packed16_5070.json) |
| `b16_8k_causal_gqa64` | 1.001× | 0.999× | 0/6 | 0/6 | [original ordinary](fa4_packed16_5070.json) |
| `b16_8k_causal_gqa128` | 1.002× | 0.997× | 0/6 | 0/6 | [original ordinary](fa4_packed16_5070.json) |

Of the 19 workloads awaiting a full-training receipt on this source, 2K causal GQA64 was closest by fifth-best speed ratio. Holding the recorded reference times fixed, it needed a 13.50% cut in RTX elapsed time. The next closest, 2K causal GQA128, needed 14.89%. The other 17 historical fifth-best ratios rounded to 1.000× or less. [Medium packed timings](fa4_ordinary_5070/medium_packed.json) · [Per-head causal timings](fa4_ordinary_5070/release_per_head_training.json) · [Packed B16 runs](fa4_packed16_5070.json)

## Measurement provenance

Each of the six blocks contains one averaged CUDA-event time per backend. Three shuffled arm orders and their reversals produced six separately timed comparisons within a single benchmark run. Replays inside a block contribute to its average. The original harness allowed a repeated order. Of the 13 rows sourced from the original packed release, two drew all six distinct permutations and 11 drew two or four. The later balanced-permutations protocol uses all six permutations, putting every backend in each position twice. A fresh-process confirmation counts as a separate run. [Original packed protocol](fa4_packed16_performance.md) · [Release measurement protocol](fa4_release_scoring.md)

| Receipt | RTX source | Member or run ID | Order seed | Replays per arm per block |
|---|---|---|---:|---:|
| [original ordinary](fa4_packed16_5070.json) | `0f2ae801ba72ed89` | `runs.ordinary` | 41 | 8 |
| [original long](fa4_packed16_5070.json) | `0f2ae801ba72ed89` | `runs.long` | 41 | 8 |
| [smoke](fa4_ordinary_5070/medium_smoke.json) | `f5aca32c6813d502` | `dff49e5347ee429e8f2dfeb00050bd14` | 233 | 40 |
| [medium packed](fa4_ordinary_5070/medium_packed.json) | `f5aca32c6813d502` | `14fd8c38326042589991f1c263c730f0` | 223 | 8 |
| [sustained 4K](fa4_ordinary_5070/sustained_clocks.tar.gz) | `f5aca32c6813d502` | `public.json` · `d760ca6b93cd4980af5b7168eae5d056` | 41 | 48 |
| [causal stripe](fa4_ordinary_5070/release_medium_stripe_changed.json) | `6fd3e0eb344c7797` | `788149723db54cfab512d7a87916f341` | 563 | 12 |
| [causal per-head](fa4_ordinary_5070/release_per_head_training.json) | `2b0c9d0869578056` | `bc44f827bdff423fb1be61e523ce4c56` | 1103 | 32 |
| [bidirectional loops](fa4_ordinary_5070/release_bidi_loops_training.json) | `8033ca69e6bef67a` | `800561c9ce48434caaa99d292041d0f8` | 1429 | 32 |

The 4K bidirectional MHA128 row uses the later telemetry run on source `f5aca32c6813d502`. Its archive records samples starting November 30, 2026 at 00:23:21 on the laptop clock. The 48-replay run measured 1.001× median and 0.998× fifth best, with six reverse-paired blocks. The preceding eight-replay medium-packed run on the same source measured 0.995× median. The original packed archive also retains a 12-block 2K bidirectional MHA128 recheck. Subsequent release measurements on that workload culminated in the six-block `8033ca69` row above. The source history, report member and run ID identify the selection where receipts omit timestamps. [Sustained 4K telemetry and block timings](fa4_ordinary_5070/sustained_clocks.tar.gz) · [Earlier medium-packed comparison](fa4_ordinary_5070/medium_packed.json) · [Original packed recheck](fa4_packed16_5070.json)
