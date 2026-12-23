# Shape-specific preparation for dense NVFP4 SiTU

The transpose and paired rotation for each of Z, the down weight, gate/up weights, input X and upstream gradient dY can now use a different tile. The experimental tuner measures whole training graphs to select them. The smallest case keeps separate derivative strips. The other three use the fused 16-value adjoint with the revised bank layout from the [adjoint study](dense_situ_adjoint.md).

## Paired layer measurements

HOME RTX 5090 GPU 1, Torch 2.15.0+cu132 and CuTe DSL 4.9. The MXFP8 control uses the existing NVFP4 regional 4/6 forward, BF16 hidden, recomputation and MXFP8 backward. The candidate uses 1×16 adaptive 4/6, paired RHT-128, MS-EDEN and stochastic E4M3 rounding. Times in µs include preparation, RNG and all GEMMs. Fullgraph Inductor with separate CUDA Graphs, fresh forward before each backward. Each comparison ran ABBABAAB, BAABABBA, BAABABBA, ABBABAAB after warmup with four-second gaps. Speedups divide the two medians within a pairing.

| Tokens × input × hidden | MXFP8 B | New F | New B | B speedup | B group range | F+B speedup |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 × 768 × 256 | 116.70 | 32.11 | 67.55 | 1.728× | 1.676–1.728× | 1.965× |
| 4,096 × 512 × 1,280 | 208.86 | 62.35 | 141.28 | 1.478× | 1.477–1.489× | 1.614× |
| 8,192 × 768 × 1,536 | 565.28 | 148.13 | 328.72 | 1.720× | 1.708–1.725× | 1.833× |
| 8,192 × 1,024 × 2,560 | 972.80 | 266.05 | 532.45 | 1.827× | 1.821–1.831× | 1.719× |

The small and medium rows include a targeted [K128 follow-up](dense_situ_partners/kpaired.json). It changes both gradient GEMMs' reduction tile sizes compared with the initial [eight-trial preparation search](dense_situ_partners/tune.json). The two 8,192-token rows use the initial search results. These are explicit measured schedules. A new search can choose differently.

The [initial paired runs](dense_situ_partners/pairs.json) isolate preparation changes against the previous schedules. Backward speedups in table order were 1.085×, 1.071×, 1.068× and 1.083×. Against MXFP8 their backward ratios were 1.629×, 1.437×, 1.720× and 1.827×. Switching to four K128 stages from two K256 stages yielded a further 1.060× and 1.030× for the first two shapes in separate pairs. The 4,096-token layer needs another 2.04 µs to reach 1.5× at the measured MXFP8 time.

## Why different tiles help

A lane can own 4, 8 or 16 consecutive elements of a 128-point rotation. Wider lanes move more butterflies into registers. At 16 values one lane owns a complete 4/6 scale selection. Summing the error as four groups of four preserves the earlier comparison order. The transpose spans 8, 16 or 32 columns. A wider tile reduces the number of blocks, so an already small operand can lose parallelism. The optional packed scale path writes four consecutive E4M3 codes per thread. It uses the exact power-of-two gap between adjacent positive codes and the same random draws. Unaligned buffers use the scalar fallback.

The [before and after GPU 0 timelines](dense_situ_partners/timeline.json) compare the 4,096-token shape with the previous and new preparation schedules, before changing GEMM K tiles. Each value is a median over 12 profiled replays. Node sums exclude gaps. GPU 0 and GPU 1 times are kept separate.

| Backward work | Before µs | After µs |
|---|---:|---:|
| Z and dY scales | 14.51 | 8.88 |
| Down weight and dY scales | 3.17 | 2.53 |
| Gate/up weight and derivative scales | 8.06 | 5.38 |
| X and derivative scales | 9.04 | 7.57 |
| **All four partners** | **34.78** | **24.35** |
| dY transpose | 5.79 | 4.70 |
| Fused dHidden and derivatives | 46.62 | 46.78 |

## Search and checks

Shape and SM count guide the initial tiles. The search compares groups of settings first, then independent per-operand changes. It offers strips when the original grid has fewer blocks than SMs. It can vary K128 separately for dW and dX, and try both in one move when a weight-gradient grid underfills the GPU. Default layer arithmetic and untuned schedules are unchanged.

All [32 preparation trials](dense_situ_partners/search.json) passed with maximum relative L2 below 0.000018 against the tuning oracle. Matched draws produced identical forward outputs and gradients against the corresponding earlier schedules. The [kernel and K-tile screens](dense_situ_partners/screens.json) support candidate selection. The layer comparisons above include the real costs. The study covers dense layers without norms, optimizer or MoE. It does not establish training convergence.

After adding the K-tile choices, a [fresh eight-trial search and separate-process reload](dense_situ_partners/cache.json) on each smaller shape passed all 16 trials and reused both winners with zero further evaluations. The small winner matched the K128 follow-up exactly. The medium winner also enabled packed scale writes. Its [compiled replay](dense_situ_partners/selected_pair.json) reached the same 141.28 µs backward median versus MXFP8. A separate pairing with scalar writes tied at 135.15 µs for both schedules. The packed write choice alone has no demonstrated advantage here.

## Reproduction

```sh
python -m pytest -q tests/test_situ_eden.py tests/test_situ_square.py tests/test_situ_ms_eden.py
python -m benchmarks.study_situ_partners prep.json
python -m benchmarks.study_situ_partners packed.json --rounds
python -m benchmarks.compare_fused_situ_eden pairs.json --backward --plans docs/dense_situ_partners/tune.json --control-plans docs/dense_situ_adjoint/tune.json
python -m benchmarks.compare_fused_situ_eden kpaired.json --backward --plans docs/dense_situ_partners/k128.json --control-plans docs/dense_situ_partners/tune.json
python -m benchmarks.compare_fused_situ_eden selected_pair.json --backward --plans docs/dense_situ_partners/selected.json --control-plans docs/dense_situ_partners/k128.json
```
