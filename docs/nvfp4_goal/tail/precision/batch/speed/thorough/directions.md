# D512 by direction and token count

The [ordered embedding and fused QKV follow-up](update/README.md) reaches 1.308× at 16K and 1.325× at 32K on complete updates. At 8K, ordered embedding alone leads at 1.216×.

[All phase samples](directions/) · [Phase medians, tails and worst groups](directions.csv) · [Whole steps](steps.csv) · [Tuning](README.md)

The [token panel follow-up](adjoint/README.md) clears both dense SiTU targets at all three sizes and lifts full updates to 1.208×, 1.267× and 1.266×. The 8K backward pass has little headroom. O projection passes every group. The original QKV forward misses at 32K. The [12-tile follow-up](update/stripes/README.md) passes on both boards. The E32 H128 expert bank needs different schedules as the expanded token matrix grows.

## Complete dense model before token panels

The 16-layer D512 H1280 byte decoder runs 512-token sequences, QK normalization, FP32 RoPE tables and BF16 causal SDPA. Both formats pay for fused prenorm packing, QKV, output, gate/up and down linears in both directions. Timing includes loss, backward, clipping, five-step per-head Muon on QKV, Muon on other hidden matrices, AdamW on the rest and BF16 refresh. Both tuned solvers matched their controls on scores, RNG and final state over 53 updates. See [search and measurement details](README.md). GPU 1 uses seed 714 and GPU 0 uses seed 713. Compare formats within a row. Hardware and seed change at 32K.

| Targets | Batch | GPU | MXFP8 → NVFP4 ms | Targets/s MX → NV | Speed | Worst group | NV ms to save for 1.30× |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [8,192](lt/d512-m8-1.json) | 16 | 1 | 20.06 → 16.73 | 408,363 → 489,768 | 1.199× | 1.199× | 1.30 |
| [16,384](lt/d512-m16-1.json) | 32 | 1 | 33.62 → 27.26 | 487,382 → 601,119 | 1.233× | 1.233× | 1.40 |
| [32,768](lt/d512-m32-0.json) | 64 | 0 | 65.97 → 53.50 | 496,702 → 612,510 | 1.234× | 1.232× | 2.75 |

The final column holds MXFP8 median time fixed. Reaching exactly 1.35× in SiTU backward alone would save roughly 0.12, 0.69 and 0.89 ms respectively if the standalone gains transferred to all 16 blocks. At 32K, reaching 1.35× in QKV forward would save another 0.06 ms. Closing both gaps would still leave about 1.80 ms per update to reach 1.30× at 32K. These estimates use phase medians and assume additive savings. These are timing runs with five setup updates and 48 timed updates, with no convergence claim.

## Layer measurements

Each cell gives **forward / backward** throughput relative to MXFP8. Bold means every group reached both goals. QKV includes its prenorm and excludes the following QK norm and rotary stage. Dense SiTU includes its prenorm. MoE here means the routed bank with fixed balanced assignments, both projections, combine, route gradients, input gradient and both weight gradients. The router, attention, shared expert and optimizer are outside the bank timing. The dense model above has no MoE.

| Layer | Target | 8K | 16K | 32K |
|---|---:|---:|---:|---:|
| QKV | 1.35 / 1.20 | **1.631 / 1.297** | **1.574 / 1.552** | 1.304 / 1.482 |
| [QKV 12-tile stripe](update/stripes/README.md) | 1.35 / 1.20 | — | — | **1.393 / 1.472** |
| O | 1.35 / 1.20 | **1.485 / 2.051** | **1.553 / 2.448** | **1.703 / 2.364** |
| SiTU H1280 | 1.35 / 1.35 | 1.869 / 1.299 | 1.977 / 1.205 | 1.921 / 1.259 |
| [SiTU H1280 token panels](adjoint/README.md) | 1.35 / 1.35 | **1.850 / 1.353** | **1.995 / 1.370** | **1.908 / 1.394** |
| E32 top-4 H128 full width | 1.35 / 1.35 | 1.259 / 1.238 | 1.299 / 1.574 | 1.320 / 1.476 |
| E32 top-4 H128 panels | 1.35 / 1.35 | — | **1.469 / 1.770** | **1.819 / 1.756** |

The dense SiTU forward-plus-backward ratios rose from 1.452×, 1.400× and 1.425× to 1.492×, 1.542× and 1.534×. The original goal scores each direction individually. For 8K experts, the [corrected normalized-input variant](../../../../../axis_tiles/README.md) cleared both thresholds on both GPUs, including the zero-row stress draw. That is a separate numerical policy.

The dynamic E32 cases use the same MXFP8 and NVFP4 schedules at all three sizes in the full-width row. The follow-up changes only the NVFP4 output and dX panel widths to 256 at 16K and 128 at 32K. At both sizes a BF16 scratch panel occupies 32 MiB. The full-width equivalents are 64 and 128 MiB. Both panel schedules reproduced the corresponding full-width outputs, four gradients and CUDA RNG state on two stochastic draws. The worst four-group ratios were 1.436 / 1.708 at 16K and 1.809 / 1.750 at 32K. The benchmark selects panels explicitly. This does not change library dispatch.

## Reproduction

Use the [same environment and board assignment](README.md#reproduce). The layer drivers compile isolated forward and backward and replay them separately with CUDA events. Each arm has 16 samples averaging 12 consecutive replays. Four groups use the same balanced order and four-second gaps as the full steps. Phase ratios follow the existing expert scorecard, the reciprocal of the median group NV/MX time ratio. The pass check uses the worst group. The FP32 reference screen checks outputs and every gradient for cosine above 0.85 and relative L2 below 0.6. It guards against large implementation errors and cannot establish learning quality.

Use GPU 1 for d512-m8-1 and d512-m16-1, GPU 0 for d512-m32-0. Set the name accordingly. Run the panels command only at 16K and 32K.

```bash
speed=docs/nvfp4_goal/tail/precision/batch/speed
name=d512-m16-1
out=results/d512
python -m benchmarks.compare_d512_directions "$speed/$name.json" "$out"
python -m benchmarks.compare_d512_panels "$speed/$name.json" "$out/$name-panels.json"
python -m benchmarks.report_d512_directions
python -m pytest -q tests/test_d512_directions.py tests/test_tail_thorough.py
```

The report command audits the archived trials and phase records in this directory.
