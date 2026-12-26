# Step overhead in four-block SiTU decoders

[Protocol](protocol.md) · [Ratios](ratios.csv) · [Three clocks and gaps](boundaries.csv) · [Per-phase and group measurements](timing.csv)

**Logging cannot explain the observed training ratio.** In the 32K E128 model, the NVFP4 update spent 29.921 ms inside the CUDA graph and 29.935 ms through host readback. The optimizer including clipping took 6.46 ms. Moving from forward and backward alone to the full graph reduced the speedup from 1.390× to 1.306×. Accounting for copies and metrics changed it by only 0.00018×.

## Complete updates relative to MXFP8

Both precision paths include QKV, O, shared and routed SiTU in the specified format in both directions. Attention uses the same causal BF16 core. Each benchmark uses the original optimizer and router settings for that model, with Muon on hidden matrices and AdamW elsewhere. All three comparisons have four decoder blocks, 512 positions, a shared H512 branch and H128 routed experts. E128 uses D768 and top four. E64 uses D1024 and top eight.

| Model | Tokens | Forward + backward | Graph including optimizer | CUDA interval | Wall through readback | Group range |
|---|---:|---:|---:|---:|---:|---:|
| [E128](e128_32mx.json) | 32,768 | 1.390× | 1.3062× | 1.3061× | 1.3061× | 1.302–1.313× |
| [E128](e128mx.json) | 65,536 | 1.382× | 1.3343× | 1.3343× | 1.3342× | 1.321–1.338× |
| [E64](e64mx.json) | 32,768 | 1.449× | 1.3795× | 1.3795× | 1.3795× | 1.376–1.383× |

At 32K on E128 the MXFP8 and NVFP4 optimizer phases cost 6.47 and 6.46 ms. At 64K they cost 6.63 and 6.65 ms. The optimizer takes roughly the same time per update even when the model processes twice as many tokens. Its share of NVFP4 graph time fell from 21.6% to 11.9%. That explains why 64K had a better complete-update ratio even though its forward plus backward ratio was slightly lower.

| Model | Tokens | MXFP8 graph / wall ms | NVFP4 graph / wall ms | NVFP4 gap p50 / p95 / p99 µs |
|---|---:|---:|---:|---:|
| E128 | 32,768 | 39.084 / 39.097 | 29.921 / 29.935 | 8.13 / 8.32 / 10.21 |
| E128 | 65,536 | 74.468 / 74.481 | 55.809 / 55.822 | 8.10 / 8.82 / 10.21 |
| E64 | 32,768 | 59.077 / 59.090 | 42.824 / 42.836 | 8.10 / 8.29 / 9.17 |

Each arm has 512 measured updates, 496 internal gaps and 16 blocks. Ratios divide the median block means of the two arms. Phase samples come from the last update per block. The graph includes GPU loss, accuracy, gradient norm, clipping, optimizer and refresh. The CUDA interval adds input copies and output metric clones. The wall clock also includes RNG handling, queuing and reading results once per 32 updates. Validation, console output and saves occur outside these windows. A pipeline that synchronizes on every step or fetches data from disk could show larger gaps.

## Inline stochastic rounding

Reusing Inductor's original random seeds keeps the exact training trajectory. The scale packers regenerate draws using the logical grid index. This avoids writing and rereading large FP32 arrays. The table reports logical write volume, which differs from actual DRAM traffic or peak memory savings.

| Model | Tokens | MiB of writes avoided | Prior → inline backward ms | Prior → inline update ms | Update gain |
|---|---:|---:|---:|---:|---:|
| [E128](../all_muon.json) | 32,768 | 488 | 13.49 → 13.02 | 30.34 → 29.90 | 1.50% |
| [E128](e128nv.json) | 65,536 | 976 | 28.77 → 27.80 | 56.70 → 55.72 | 1.75% |
| [E64](e64nv.json) | 32,768 | 800 | 22.28 → 21.45 | 43.51 → 42.82 | 1.61% |

The E64 forward phase rose by 0.17 ms in the paired comparison, partly offsetting the backward saving. Same-precision comparisons check every training triplet and require equal model parameters, optimizer state and RNG at five checkpoints. The initial E64 run used a different evaluation mode, which changed validation readings. We discarded it and restored the original gradient-enabled evaluation. The accepted comparisons reproduced all training and validation readings of each archived arm. The 32K E128 same-precision comparison comes from the [prior experiment](../README.md).

The benchmark-only pass remains opt-in. Byte tests cover projection packing, routed scatter with permuted destinations and top four, six or eight, and paired dense SiTU up to H2560. These tests verify numerical equivalence on additional shapes. Throughput here covers only the full models in the tables. All runs use seed 711 and provide no new independent convergence samples.
