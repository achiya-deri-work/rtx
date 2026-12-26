# Faster column selection for E128 training

**NVFP4 sustained 1.304× full MXFP8 with Muon and 1.335× with AdamW including validation and local logging.** All eight interleaved groups passed 1.30×. The closest was 1.30021×. A repeat at different clocks or on another model could cross that threshold in either direction.

[Protocol and reproduction](protocol.md) · [Training windows](timing.csv) · [Fixed-precision comparison](same.csv) · [Routing schedules](screen.csv) · [Validation reuse experiment](refresh.md)

## Full-model comparison at 32K

Both precision arms use the new routing layout. Training includes forward, backward, clipping, optimizer and readback of training metrics. The wall comparison includes validation in MXFP8 every 100 updates on the same 524,288 targets and a local log flush. The speedup is the median paired ratio across four groups. Individual time columns are medians over 16 windows per arm, divided by 100. Throughput uses all measured wall intervals, including validation.

| HOME RTX 5090 | MX training ms | NV training ms | Training speedup | MX wall ms | NV wall ms | Wall speedup | Wall group range | MX / NV targets per second |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [0 AdamW](qblive0.json) | 35.163 | 25.862 | 1.359× | 37.004 | 27.703 | 1.335× | 1.3303–1.3364× | 884,869 / 1,180,053 |
| [1 Muon](qblive1.json) | 37.402 | 28.198 | 1.326× | 39.271 | 30.083 | 1.304× | 1.3002–1.3074× | 834,514 / 1,088,178 |

The 165.6M-parameter causal decoder has four D768 blocks, 12 heads of width 64, RMS prenorm, QK normalization, FP32 RoPE and a BF16 attention core. Each of the 64 sequences has 512 positions. The shared SiTU width is 512. Each token uses four of 128 routed H128 experts. Precision labels cover QKV, O, routed and shared expert projections in both directions. The MXFP8 control uses MXFP8 throughout those projections.

Both optimizers and both formats reproduced their archived training loss, accuracy and gradient norm on all 1,700 updates per arm and all 17 primary validation means per arm. These replays of seed 711 test implementation equivalence. The [fixed-token Muon quality result](../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/README.md) is unchanged. The separate [8K layer study](../published_grid/priority/solver/partners/README.md) still misses the forward target under ordinary stores.

## What changed

In the earlier twelve-step [training trace](../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/finish64/live/paired/shared_dx/kernels.csv), the 20 column quantiles took about 0.84 ms per NVFP4 step. In the previous layout, neighboring threads working on one expert loaded scores 512 bytes apart.

The [CuTe producer](../../../benchmarks/situ_qb_columns.py) reads one row per warp, subtracts expert prices to find the fifth-largest margin and subtracts that cutoff from the original scores. Eight warps stage their results through shared memory with one padding word per row. The producer writes directly into the column layout so the existing four-pass byte selector reads consecutive values. There is no separate transpose launch. The 16 MiB FP32 scratch is visible to Inductor. All five rounds, the tie break, the final top four, quota repair and differentiable routing remain in place.

This is a benchmark-only specialization for 32,768 tokens and 128 experts. It runs in a fresh process and installs the experiment during routing plan construction. The public router, autotuning cache and numerical defaults are unchanged.

## Isolating the layout change

Five rounds of pricing and initial assignment fell from 383.09 to 201.81 µs on [GPU 0](qb0.json) and from 370.93 to 196.74 µs on [GPU 1](qb1.json). Eight producer warps won on GPU 0. Sixteen warps were 0.4% quicker on GPU 1. The complete models both used eight. Pricing alone predicts savings of 0.70–0.73 ms for four blocks.

The [fixed-precision driver](../../../benchmarks/compare_situ_qb_columns.py) then changed only the routing implementation. Median times and paired gains follow. These are separate runs from the precision ratios above.

| NVFP4 training | Forward ms | Backward ms | Optimizer ms | Update ms | Update throughput gain |
|---|---:|---:|---:|---:|---:|
| [AdamW](qbsame0.json) | 9.971 → 9.291 | 13.112 → 13.119 | 3.712 → 3.714 | 26.853 → 26.191 | 2.51% |
| [Muon](qbsame1.json) | 10.171 → 9.532 | 12.784 → 12.779 | 6.049 → 6.039 | 29.030 → 28.362 | 2.35% |

All eight groups improved. The two versions matched on the 524 training triplets of each optimizer and the state and validation checks at steps 12, 140, 268, 396 and 524. Incremental resident allocations rose by 2.25 MiB with AdamW and 0.50 MiB with Muon. Setup including initial compilation took 29.5 → 10.1 seconds on AdamW and 9.7 → 35.3 seconds on Muon. The first arm paid the larger setup cost in both orders, so the setup differences do not isolate compilation cost.

The [selector tests](../../../tests/test_situ_qb_columns.py) compare the intermediate columns and all output price bits against existing kernels, plus a sorted FP32 reference. They include ties, nonfinite values, signed zeros, nearly equal scores and replay with new inputs. The assignment probe checks integer IDs and loads on each changed input. No claim is made for other sequence pools, expert counts or GPUs.
