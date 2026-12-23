# Training forward in dense NVFP4 SiTU-GLU

The [native TMA and ping-pong follow-up](dense_situ_pingpong.md) tests the first priority below across eight shapes.

Giving each warp 256 consecutive BF16 elements speeds up forward on all four measured shapes. The largest remaining target is the fused gate/up GEMM. This study follows the [shape-specific gradient tiles](dense_situ_tiles.md) and uses those [saved plans](dense_situ_tiles/selected.json) as its control.

## Matched full-layer timings

Each row compares two compiled CUDA graphs on the same HOME RTX 5090. Times in µs include current-step scale reductions, all packing and BF16 preactivation saves. Backward includes random draws for MS-EDEN. No optimizer, normalization, MoE or compilation time is included. Output width equals input width.

| Tokens × input × hidden | GPU | Previous F | New F | Forward speedup | Range over 4 groups | Previous F+B | New F+B | F+B speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 × 768 × 256 | 0 | 32.88 | 29.19 | 1.126× | 1.117–1.138× | 94.18 | 90.56 | 1.040× |
| 4096 × 512 × 1280 | 1 | 59.19 | 51.56 | 1.148× | 1.146–1.154× | 181.78 | 175.15 | 1.038× |
| 8192 × 768 × 1536 | 0 | 145.94 | 133.98 | 1.089× | 1.086–1.093× | 478.01 | 466.89 | 1.024× |
| 8192 × 1024 × 2560 | 1 | 249.56 | 230.93 | 1.081× | 1.080–1.086× | 774.46 | 755.50 | 1.025× |

[GPU 0 pairs](dense_situ_forward/c-pairs.json) · [GPU 1 pairs](dense_situ_forward/e-pairs.json) · [Selected schedules](dense_situ_forward/staged.json)

Torch 2.15.0+cu132, CuTe DSL 4.9, fullgraph Inductor. Each observation averages eight fresh forward/backward pairs. The orders were ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Speedups use the ratio of pooled arm medians in the `previous` comparison. Group ranges use separate within-group medians, so they need not contain the pooled ratio. These describe variation within one session. The MXFP8 comparison in each file is a separate measurement with a different forward algorithm.

Outputs and gradients for X, gate/up and down matched elementwise with identical stochastic draws on all four shapes. Graph replay also passed finite checks and gradient alignment checks against FP32 on both ordinary inputs and inputs with every 32nd row multiplied by 12. This is a layer comparison. The [training curves](dense_situ_convergence.md) predate this layout.

## What changed

The original packing warp takes 16 values from each of 16 rows, which supports a shared 16×16 scale. With independent 1×16 scales we can instead walk 16 consecutive groups. Each lane still has eight values, exchanges with the lane 16 away and evaluates the same two 4/6 errors in the same order. Row indexing uses the flattened position so widths such as 128 and 384 work even when a warp crosses a row boundary. The scale layout in memory is unchanged.

The experimental tuner starts with `linear_pack=True`, `gate_stripe=True` and `gate_staged=True` and can switch back. The explicit schedule defaults remain unchanged. The down projection can choose four K128 stages separately from dX and dW when both K128 and K256 are legal. Only the medium row uses this change. The tuning cache revision is 8.

[Isolated pack and down trials](dense_situ_forward/pack.json) compare each buffer bytewise. X, G and W refer to the input, gate/up and down weight. Linear uses the new mapping. Vec adds explicit 128-bit reads and adj pairs adjacent lanes. The weight-only shortcut dropped division by a tensor of ones and changed a few scale decisions, including six gate/up scales and three down scales on the widest shape. We kept that division. Small down projection output tiles gave no consistent advantage. Short isolated replays have visible timing quantization. Use the full-layer pairs above for speedup claims.

## Separating the packing and down-projection changes

Before adding the staged gate, forward speedups in shape order were 1.077×, 1.115×, 1.049× and 1.042×. [GPU 0](dense_situ_forward/a-pairs.json) and [GPU 1](dense_situ_forward/b-pairs.json) used these [intermediate schedules](dense_situ_forward/selected.json). An [additional medium pair](dense_situ_forward/medium-pairs.json) held packing fixed. K128 shortened forward from 55.34 to 53.36 µs. Backward went from 122.58 to 124.11 µs, leaving only 1.002× for the full pair. This is a tuning option with a small training benefit on this shape.

## Where the time goes before changing the gate

Times are sums of per-node medians from 12 Nsight Systems graph replays on GPU 0. Nsight Compute ran separately on GPU 1 with per-node kernel replay, no clock control and no cache flush. All 150 forward and backward graph nodes were joined by launch order and checked for matching kernel and launch geometry. The percentages use the forward kernel sum, excluding launch gaps. The paired event times above are the end-to-end measurement.

| Tokens × input × hidden | Three packs µs, old → new | Pack L2 MB, old → new | Amax, equalization and factors µs | Fused gate/up µs | Gate share | Gate tensor activity | Down µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 × 768 × 256 | 8.00 → 5.25 | 11.93 → 6.51 | 7.39 | 7.98 | 33% | 8.9% | 3.87 |
| 4096 × 512 × 1280 | 10.82 → 6.91 | 20.63 → 11.90 | 8.29 | 28.62 | 56% | 17.9% | 6.85 |
| 8192 × 768 × 1536 | 23.07 → 14.38 | 54.93 → 27.56 | 21.41 | 78.58 | 59% | 25.0% | 19.68 |
| 8192 × 1024 × 2560 | 36.59 → 24.91 | 90.24 → 45.85 | 30.64 | 153.42 | 62% | 29.0% | 39.87 |

[Before counters](dense_situ_forward/report.json) · [After counters](dense_situ_forward/after-report.json) · [Before events](dense_situ_forward/events.json) · [After events](dense_situ_forward/after-events.json)

The medium down projection fell from 8.16 to 6.85 µs. Its local load/store sector counts fell from 131,072 each to 20,480 and 6,144. Tensor activity rose from 27.8% to 35.4%. The widest down projection already reaches 59.8% tensor activity. Activity is the fraction of elapsed cycles with tensor pipe activity, distinct from achieved FLOP/s divided by theoretical peak.

## Gate/up experiments

The [diagnostic screen](dense_situ_forward/gate.json) runs a single gate/up kernel per graph with fixed packed operands. The widest layer took 162.6 µs in isolation. Omitting the BF16 save gave 145.7 µs. Substituting a plain product for SiTU gave 148.8 µs. Keeping only amax/6 gave 157.9 µs. Omitting hidden packing gave 149.0 µs. Each removes necessary work or changes the numerics. These differences overlap and cannot be added. Assigning all 16 elements to one lane preserved bytes but only reached 160.0 µs. Three stages, four-way unrolling and packed scale stores yielded small or inconsistent gains. Having the producer warp handle scales took 394.3 µs.

### Staged scales and a full group per lane

A [second screen](dense_situ_forward/staging.json) captured ten kernel calls per graph to reduce replay gaps. Every configuration matched all three buffers byte for byte. The table shows median µs per kernel across eight alternating-order samples of five graph replays each. Compare within this screen because graph size and GPU clocks can change isolated timings.

| Tokens × input × hidden | Striped baseline | Staged scales | Staged + K unroll 4 | Full group alone | Combined |
|---|---:|---:|---:|---:|---:|
| 2048 × 768 × 256 | 7.99 | 7.72 | 7.72 | 7.89 | 7.58 |
| 4096 × 512 × 1280 | 28.41 | 27.71 | 27.45 | 27.81 | 26.93 |
| 8192 × 768 × 1536 | 82.57 | 80.55 | 80.02 | 81.17 | 78.35 |
| 8192 × 1024 × 2560 | 159.66 | 154.29 | 154.00 | 157.28 | 151.59 |

The combined schedule (`wholestu4` in the screen) keeps two scale slots and the scale-ready barrier. The intervening iteration's barrier separates a slot's final read from its next write, removing the extra recycle barrier. The TMA consumer release and async fence remain. After SiTU, a lane reads both halves of a 1×16 group, keeps the original two eight-value loss reductions and writes the two selected words together. This removes the cross-lane peak and two loss exchanges. The old striped epilogue remains available with `gate_staged=False`.

### Reproducing the paired test

Run from the repository root on an idle SM120 GPU. The command measures all four shapes on that device. To replicate the two-device split, pass a subset of the candidate JSON on each GPU.

```bash
python -m benchmarks.compare_fused_situ_eden /tmp/situ-forward.json \
  --backward --replays 8 \
  --plans docs/dense_situ_forward/staged.json \
  --control-plans docs/dense_situ_tiles/selected.json
```

## Final profile and next targets

[Final Nsight report](dense_situ_forward/staged-report.json) · [Concurrent replay checks](dense_situ_forward/replay.json)

| Tokens × input × hidden | Staged gate µs | Gate share | Tensor activity | Barrier stalls before → after | Pack µs | Reduction and factors µs | Down µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 × 768 × 256 | 7.52 | 31% | 9.5% | 13.3 → 9.9% | 5.23 | 7.36 | 3.84 |
| 4096 × 512 × 1280 | 26.98 | 55% | 20.0% | 15.3 → 13.2% | 6.86 | 8.32 | 6.82 |
| 8192 × 768 × 1536 | 73.79 | 57% | 26.4% | 14.4 → 11.2% | 14.42 | 21.18 | 19.89 |
| 8192 × 1024 × 2560 | 144.10 | 60% | 31.2% | 15.8 → 12.7% | 24.61 | 30.70 | 40.29 |

Gate occupancy stayed near 35%. The staged gate used 71–79 registers per thread with zero local load or store sectors on all four shapes. In a separate check, five independent streams replayed graphs for K = 128, 384, 640, 1280 and 1024 with 4, 8 or 16 MMA warps. Each graph compared preactivation bytes, FP4 payloads and scales against the original gate on each replay. All 640 comparisons matched, including zero rows and rows scaled by 12. This checks these cases only.

1. **Overlap the gate epilogue with the next GEMM tile.** The widest gate moves 569 MB through L2 and spends 144 µs at 31% tensor activity. Try a ping-pong schedule with native scale loads. Measure the complete path including any change to how forward stores the gate weights and how backward reads them. A further 10% reduction in gate time would save about 14.4 µs on the widest shape.
2. **Reduce launch count for small layers.** Eleven of 16 forward nodes handle reductions and factors. Test one grid for the three independent peak reductions, then combine their finalization with the factor construction. Keep current-step scaling and the exact 4/6 decision. On the smallest layer all three packs and the reduction work together take 12.59 of 23.95 µs of kernel time.
3. **Reuse weight preparation across microbatches when the weights stay fixed.** This can avoid two peak scans and two packs per additional forward. It requires invalidation on weight changes and sufficient space for the two packed operands. The single-forward numbers above assume fresh weights.
