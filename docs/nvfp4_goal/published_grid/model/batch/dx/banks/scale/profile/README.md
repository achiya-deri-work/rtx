# E128 projection scheduling and early repair

[Reproduction](protocol.md) · [Training steps](steps.csv) · [Isolated directions](directions.csv) · [Assignment](assignment.csv) · [32K kernels](s32.csv) · [64K kernels](s64.csv) · [Replay gaps](../../README.md#direct-measurement-of-gaps)

The four-block D768 decoder uses 128 H128 experts, top-4 routing and a shared H512 branch. Each sequence has 512 causal targets. Both formats use the same deterministic BF16 attention core. The projection and SiTU operands change between MXFP8 and NVFP4. The router uses FP32 in both.

## Complete training updates

All three new runs matched the corresponding original loss, accuracy and gradient norm at each of 524 training steps and all five validation checks, independently in each format. This tests implementation equivalence within each format. The two formats have different loss trajectories.

| Tokens and schedule | MXFP8 ms | NVFP4 ms | NVFP4 targets/s | F+B ratio | Update ratio |
|---|---:|---:|---:|---:|---:|
| [32K original](../shallow.json) | 41.69 | 33.79 | 969,687 | 1.302× | 1.234× |
| [32K fused repair](fused32.json) | 41.10 | 33.14 | 988,678 | 1.310× | 1.240× |
| [64K original](../long.json) | 79.64 | 65.79 | 996,199 | 1.240× | 1.211× |
| [64K projections](winner.json) | 79.55 | 65.44 | 1,001,475 | 1.249× | 1.216× |
| [64K projections and fused repair](fused.json) | 77.71 | 63.56 | 1,031,079 | 1.256× | 1.223× |

These are ratios of median times. The 32K pair used GPU 1 and the 64K runs used GPU 0. Compare schedules within each pool. Each run interleaved formats. Changes between schedules are separate runs. The 64K NVFP4 throughput increased by 3.5% and the 32K throughput by 2.0%. Both formats benefit from faster routing. With the new MXFP8 controls held fixed, NVFP4 still needs to shed 1.52 ms at 32K and 3.79 ms at 64K to reach 1.30×. The optimizer alone takes 7.19 ms and 7.72 ms respectively. At 64K the forward plus backward ratio itself still misses 1.30×.

The fused router is a benchmark option. The original defaults are unchanged. [Step distributions](steps.csv) include p50, p95, p99 and peak allocated memory. Each percentile uses 16 block averages per format. Validation and checkpoint time are excluded.

## Forward and backward

Each cell gives MXFP8 time divided by NVFP4 time in each direction. GPU 1 used synthetic inputs and fixed assignments for the expert bank. These isolated projections exclude QK normalization, RoPE and attention. Each of the four timing groups must clear 1.35× in forward, 1.20× in projection backward and 1.35× in SiTU backward.

| Component | 32K forward / backward | 64K original | 64K retuned |
|---|---:|---:|---:|
| QKV | 1.624 / 1.416 | 1.603 / 1.431 | 1.786 / 1.430 |
| O | 1.420 / 1.998 | 1.315 / 1.881 | 1.428 / 1.921 |
| Shared SiTU | 1.545 / 1.432 | 1.432 / 1.415 | unchanged |
| Routed SiTU | 1.728 / 1.884 | 1.460 / 1.545 | unchanged |

The 64K O forward missed in the original schedule. The [slab screen](pack.json) suggested consuming the packed input sooner. The new experimental `k256_split` option packs the weight once per forward and reuses a single input buffer on the same stream. It consumes 32K rows at a time for O and 16K for QKV. It saves BF16 inputs for backward. The direct projection tuner proposes this only for the measured 65,536 × 768 input with 768 or 2,304 outputs and no column prepack.

The [O](output.json) and [QKV](qkv.json) screens held backward fixed. Four MXFP8 and five NVFP4 forward schedules competed per projection. We retained exact outputs and gradients and required at least 1.5% lower forward latency to switch. MXFP8 QKV switched from n2 to n4. Both NVFP4 projections selected the split. The slowest group ratios for O and QKV forward were 1.415× and 1.760× on a different input seed.

## What scales poorly

Each [trace](s64.csv) covers 12 updates per format on GPU 0. We verified the 12 warmup and 12 measured training readouts against that run's saved history. The table gives the median duration summed across calls of each kernel within a step. Multiple kernels can overlap. These figures should not be added to predict wall time.

| Selected NVFP4 kernels | 32K ms | 64K ms | Excess over twice 32K ms |
|---|---:|---:|---:|
| PingPongGemm across projections and MLPs | 4.03 | 9.09 | 1.02 |
| TokenReduce | 0.41 | 1.62 | 0.81 |
| WidePanelGemm | 0.34 | 1.18 | 0.51 |
| Masking for repair proposals | 0.29 | 1.46 | 0.88 |
| StripedFlatColumns cached kernel | 0.97 | 2.46 | 0.53 |
| PairPack | 0.19 | 0.56 | 0.19 |

The [panel sweep](movement.json) tested 36 input-gradient and 12 combine schedules. Best observed improvements were 1.2% and 0.5% respectively. We kept both prior choices.

## Early repair

For the first 16 repair rounds the router selects 16 candidates and uses the first four. Computing the mask inside the row selector removes the full masked FP32 matrix. The kernel keeps the full 16-way ranking so equal scores retain their original order. We count eligible scores across all four 32-column stripes before deciding whether the sixteenth value must be negative infinity. Later rounds still use the full candidate pool for diversity.

The [conditional assignment graph](repair.json) reproduced IDs, loads and iteration counts on ties, skewed scores and random scores. Times below include five initialization rounds and repair on the random input. The benchmark's internal label `nv` denotes the fused FP32 implementation. The two arms share precision.

| Tokens | Original µs | Fused µs | Speedup | Weakest group |
|---|---:|---:|---:|---:|
| 32,768 | 852.73 | 720.94 | 1.183× | 1.175× |
| 65,536 | 1,534.11 | 1,253.72 | 1.224× | 1.219× |
