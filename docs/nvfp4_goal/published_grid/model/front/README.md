# H128 training with fused QK normalization and tuned shared experts

**Complete Muon updates reached 1.112× on E64 and 1.103× on E128 against equally optimized MXFP8.** Both miss the 1.30× target. At the observed MXFP8 median, NVFP4 needs to save another 1.80 ms on E64 and 2.43 ms on E128. The changes are experimental and leave production dispatch unchanged.

[Full timings](tuned_costs.csv) · [Speedups by phase](tuned_ratios.csv) · [Isolated components](phases.csv) · [Learning curves as CSV](validation.csv) · [Earlier H128 optimizer results](../muon/README.md)

## Full updates on the two RTX 5090s

These are two separate four-arm comparisons. The first varies the embedding and QK code in both formats. The second holds those changes fixed and varies schedule selection. Each uses the same [model recipe](../README.md), cached Sinkhorn, wide quota selection, five-step H128 CuTe Muon and AdamW on the remaining parameters. Both include BF16 causal attention, all routing, optimizer work and weight refresh. Timing starts after compilation, warmup and graph capture. E64 runs on GPU 1 at 4,096 local tokens. E128 runs on GPU 0 at 8,192 tokens.

| Tuned model | Precision | Targets/s | Update p50 / p95 / p99 ms | F / B / clip and update ms | Resident MiB |
|---|---|---:|---:|---:|---:|
| E64 D1024 top-8 | MXFP8 | 300,133 | 13.65 / 14.43 / 14.49 | 3.07 / 4.31 / 6.80 | 1,596 |
| E64 D1024 top-8 | NVFP4 | 333,153 | 12.29 / 12.75 / 13.12 | 2.68 / 3.35 / 6.82 | 1,441 |
| E128 D768 top-4 | MXFP8 | 465,980 | 17.58 / 18.37 / 18.39 | 4.49 / 5.94 / 7.67 | 2,035 |
| E128 D768 top-4 | NVFP4 | 513,578 | 15.95 / 16.65 / 16.73 | 4.03 / 4.68 / 7.68 | 1,943 |

Percentiles describe 16 event samples of 32 updates per arm. Each pair follows ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps and reversed ordering on GPU 1. Report the reciprocal median within-group time ratio. The lowest group ratios for NVFP4 versus MXFP8 were 1.110× and 1.091×. Setup seconds per arm are in the timing CSV. They depend on process caches and capture order, as does incremental resident storage. The phase columns use separate event-instrumented captures. They do not sum to the uninstrumented p50. Forward plus backward alone reached 1.222× and 1.197×. Optimizer work is only part of the gap.

### Ordered embedding and fused QK

The [baseline Nsight Systems traces](optimized.csv) covered 12 warm updates per format and model on the optimized router and Muon solver. The first 24 losses, accuracies and gradient norms matched the archived run. The embedding adjoint alone took 226 µs on E64 and 466 µs on E128 in NVFP4. Two separate Inductor kernels for query and key normalization took another 244 and 374 µs in total. The traces also include rotary, backward and layout work. Overlapping kernels can double count time.

Named routing kernels took 0.93 ms on E64 and 1.82 ms on E128 in NVFP4. In MXFP8 they took 0.93 ms and 1.83 ms. Quota selection accounted for 0.41 and 0.63 ms of those NVFP4 totals. The cached column reductions and their output passes took only 0.19 and 0.28 ms. Improving quota selection would benefit both formats. It cannot explain the remaining difference between them.

The [ordered embedding gradient](../../../../../benchmarks/d512_embedding.py) sorts the byte IDs stably and gathers gradients in input order with FP32 summation. Each warp handles 32 channels. The [paired QK kernel](../../../../../benchmarks/tail_fast_rope.py) loads Q and K from the packed projection, runs head RMSNorm and interleaved RoPE with FP32 tables and arithmetic, retains the BF16 rounding after norm, and returns V as a view. Backward packs the three gradients and emits partial affine gradients. The reduction order changes training trajectories.

| Paired comparison | E64 | E128 |
|---|---:|---:|
| MXFP8 with both changes vs original MXFP8 | 1.064× | 1.089× |
| NVFP4 with both changes vs original NVFP4 | 1.067× | 1.090× |
| NVFP4 vs MXFP8 after both changes | 1.088× | 1.077× |

[First comparison timings](costs.csv) and [ratios](ratios.csv) include both controls. The original arms reproduced all 524 training metrics and five held-out checks. The new QK implementation requires its own learning check.

### Schedule search

The [screen](../../../../../benchmarks/tune_situ_h128_front.py) used seven plans per projection per format, seven NVFP4 shared expert schedules and all three explicit MXFP8 shared gate tiles. Each trial captured forward plus all gradients, checked the outputs and RNG against its own format's starting point, and timed ten alternating rounds of 16 replays. Retain a schedule with zero measured discrepancy when its median time drops by at least 1.5%. This is a focused local screen. The routed bank kept its existing schedule.

- In [E64](hopt64.json) and [E128](hopt128.json) the H512 shared expert benefited from the paired wide derivative, joint dY preparation, packed scale writes, 64×64×256 partner tile, 64×64 down dW and 64×128 gate/up dW. Its NVFP4 time fell from 158 to 118 µs and from 246 to 174 µs.
- Both QKV projections and E64 O selected K128 forward, K256 dX and a full dW tile, submitting dW first. E128 O kept K256 forward and used K128 dX with a 64×128 dW tile. Every selected MXFP8 configuration stayed the same. Its repeat measured 1.000× on each board.
- Against the changed QK path alone, the new schedules sped up complete NVFP4 updates by **1.99% and 2.56%**. The backward phase sped up by 7.1% and 8.3% respectively. The schedule change reproduced every training loss, accuracy, gradient norm and all five validation checks at updates 12 through 524 in each format.

## Component qualification

The [independent timing runs](phases.csv) use fresh inputs, fullgraph compilation and separate captured forward and backward. Both formats pay for packing. QKV excludes prenorm and rotary. The shared expert includes both projections, SiTU and all gradients. Each pair uses four balanced groups with 12 replays per sample. The final columns show the slowest group ratios. Both thresholds must pass in every group. Outputs and gradients were checked against FP32 before timing with the existing cosine and relative L2 screen.

| Model and operation | F | B | F+B | Lowest F / B | Both pass |
|---|---:|---:|---:|---:|---|
| E64 QKV | 1.665 | 1.379 | 1.456 | 1.654 / 1.376 | Yes |
| E64 O | 1.562 | 1.185 | 1.295 | 1.522 / 1.149 | No |
| E64 shared | 1.312 | 1.214 | 1.245 | 1.306 / 1.212 | No |
| E128 QKV | 1.682 | 1.409 | 1.473 | 1.665 / 1.398 | Yes |
| E128 O | 1.650 | 1.734 | 1.711 | 1.632 / 1.716 | Yes |
| E128 shared | 1.368 | 1.491 | 1.450 | 1.359 / 1.489 | Yes |

The routed experts use the [earlier optimizer summaries](../../README.md). E128 routed forward remains below target. At E64, reaching the three missed component medians would save about 40 µs across four blocks if standalone times added directly. That accounts for only about 2% of the remaining step gap.

## Longer Muon check

[Protocol](protocol.md) · [Runtime and peak memory](runtime.csv) · [Late averages](late.csv) · [Individual validation points](validation.csv)

On seed 711 the four new runs reproduced their corresponding first 524 training scores exactly. Step-zero common BF16 validation, weights and training data matched the earlier study. All metrics and optimizer states remained finite. Compare late means at reference steps 2,600 through 3,000. NVFP4 had 3,330 steps on E64 and 3,279 on E128 at the final time budget. The maximum timing discrepancy was 0.024% over ten measured points. Accuracies are next-byte percentages. Deltas are NVFP4 minus MXFP8.

| Model | Sustained targets/s MX → NV | Peak MiB MX → NV | Loss MX | NV at equal data | NV at equal time | Equal-time accuracy MX → NV |
|---|---:|---:|---:|---:|---:|---:|
| E64 | 300,775 → 334,969 | 1,983 → 1,921 | 0.81645 | 0.82150 | 0.81914 | 74.772 → 74.866 |
| E128 | 469,564 → 514,563 | 2,804 → 2,712 | 0.71803 | 0.73144 | 0.72207 | 77.595 → 77.406 |

Peak allocation includes token IDs and the common BF16 evaluation model. Time covers updates 101–3,000, excluding validation. The five equal-time evaluations use actual updates and exclude setup. With common BF16 evaluation the equal-time loss deltas are +0.00136 on E64 and +0.00236 on E128. Each precision won some native points. This check leaves quality parity open.

**Keep the fused QK path opt-in.** At equal data, switching to the new implementation changed late loss versus the [same seed before fusion](../learning/README.md) by −0.00351 MX and +0.00060 NV on E64, and +0.01057 MX and +0.01340 NV on E128. E128 worsened in both formats. A single seed cannot establish a systematic loss penalty. The original ordered embedding alone changed early scores, so this study cannot attribute the difference to QK.

## Preserving the original training trajectory

The follow-up kept the original compiled QK normalization and RoPE. It passed FP32 gradients into the ordered embedding reduction and cast the result to BF16. Previously the custom operator accepted a BF16 input, rounding each contribution before the FP32 sum. The FP32 input keeps the producer precision used by the compiled reference on this setup.

Each board interleaved six runs. For each precision we measured the original implementation, the ordered FP32 embedding alone and that embedding with the same selected schedules as above. Every pair followed the same four order groups as the first comparison. Within each precision all 524 training losses, accuracies and gradient norms matched the original. Validation, optimizer state and RNG matched at steps 12, 140, 268, 396 and 524. This checks the implementation change within each precision. It does not establish equal quality between precisions or long-run convergence.

| Model | NVFP4 embedding gain | Additional schedule gain | MXFP8 → NVFP4 update p50 | F+B speedup | Update speedup |
|---|---:|---:|---:|---:|---:|
| E64 D1024 4K | 1.019× | 1.015× | 14.31 → 12.96 ms | 1.202× | 1.104× |
| E128 D768 8K | 1.027× | 1.021× | 18.68 → 16.94 ms | 1.183× | 1.103× |

[Timings](exact/costs.csv) · [Ratios](exact/ratios.csv) · [E64](exact/hexact64f32.json) · [E128](exact/hexact128f32.json)

Run `python -m benchmarks.report_situ_h128_front --exact` from the repository root to audit the archived measurements and regenerate both tables. The benchmark uses `--variant ordered_fp32 --screen` with the corresponding hopt file.
