# Learned router conditioning on E128

[Protocol and reproduction](protocol.md) · [Four-pool controls](../README.md)

The starting point already learns one scale and bias per layer after normalizing projected tokens and expert vectors. We tested changes to the **logit distribution before log-sigmoid**. The model learns through the selected gates. Hard choices still use exact balancing and no surrogate gradient.

## Short screen

Bidirectional NVFP4, 64 sequences of 512 tokens, 128 routed experts, top four. Each cell shows AdamW / Muon plus AdamW. The runs share initial weights, masked training data, five per-sample Sinkhorn steps and four quota pools. All policies use three price updates unless indicated. Timing includes backward and optimizer work.

| Logit treatment | Initial surplus | Repair rounds | Validation error, % | Update speed vs control |
|---|---:|---:|---:|---:|
| Existing learned scale and bias | 18,694 / 26,809 | 6.62 / 6.81 | 15.006 / 15.072 | 1.0000 / 1.0000 |
| Per-token RMS | 16,138 / 18,970 | 7.06 / 7.12 | 15.318 / 15.156 | 0.9986 / 1.0001 |
| Per-token centered RMS | 15,580 / 20,685 | 6.56 / 7.00 | 15.193 / 15.172 | 1.0006 / 1.0006 |
| Per-token RMS, initial gain 2 | 22,571 / 24,127 | 6.75 / 6.88 | 15.258 / 14.737 | 0.9969 / 1.0002 |
| Per-expert centered RMS | 5,487 / 11,692 | 6.50 / 7.38 | 15.086 / 15.091 | 0.9943 / 0.9934 |
| Initial gain 0.5 | 12,086 / 17,792 | 6.62 / 6.75 | 15.322 / 15.166 | 1.0012 / 1.0002 |
| Initial bias −2 | 7,772 / 16,222 | 7.12 / 7.50 | 14.594 / 14.662 | 0.9987 / 0.9981 |
| Existing, one price update | 35,021 / 34,039 | 7.12 / 7.00 | 15.246 / 14.954 | 1.0076 / 1.0087 |
| Per-expert centered RMS, one price update | 11,503 / 18,244 | 7.19 / 7.06 | 15.023 / 14.991 | 1.0026 / 1.0025 |

Surplus counts excess assignments after the price updates and before repair. Each layer has 131,072 assignments. Repair rounds and surplus are averages across 16 layer snapshots at steps 140, 268, 396 and 524. Validation error uses 78,848 masked targets at step 524. Ratios are paired against a fresh live control within each process.

- The per-expert transform reduced excess assignments by 71% with AdamW and 56% with Muon. It also increased median backward time by 170 and 159 µs. Lower surplus did not reliably save a round. Parallel repair ends only when the last pool finishes.
- Doubling the starting gain with RMS increased the mass assigned to selected experts, but it did not shorten repair. The −2 offset makes the sigmoid less saturated at high scores. The average fourth-to-fifth probability gap more than doubled with both optimizers, yet the repair loop took longer. Confidence and quota conflicts measure different things.
- A single price update with the original learned router improved median forward time by 207 and 244 µs. All eight paired timing groups improved on full updates. Validation moved in opposite directions between optimizers. This remains a benchmark candidate.

[Per-token and expert RMS](cond_summary.csv) · [Centered and sharper logits](csharp_summary.csv) · [Scale and bias](csoft_summary.csv) · [One price update](cone_summary.csv)

## Matched 3,000-step confirmation

Moving the learned bias starting point from zero to −2 improved held-out error and loss with both optimizers at effectively unchanged throughput. This used three price updates in every arm. The combined test below measures the effect of changing both settings.

| Optimizer | Loss, original → shifted | Error, original → shifted | Change | Complete update speed |
|---|---:|---:|---:|---:|
| [AdamW](longbias0.json) | 0.20355 → 0.19500 | 6.273% → 6.017% | −0.256 pp | 0.99871× |
| [Muon plus AdamW](longbias1.json) | 0.20855 → 0.20017 | 6.547% → 6.279% | −0.268 pp | 1.00006× |

The shifted router learned a mean bias of −2.446 with AdamW and −2.290 with Muon across four layers. Its effective gains reached 1.334 and 1.427. Across the nine post-warmup snapshots, the mean surplus fell by 62% and 46%, respectively, but repair rounds rose from 6.64 to 7.00 and from 6.94 to 7.28. A lower number of moves alone does not eliminate a full pass through the repair kernels.

These are paired results for seed 741 and 98.30 million training tokens per arm. The final scores cover 630,784 masked targets in a separate holdout per arm. Both original histories matched the archived NVFP4 pooled runs for all 3,000 steps. No change to the public router or its initialization.

[Final scores and sustained timing](longbias_late.csv) · [Regular validation and router trajectory](longbias_trajectory.csv) · [Snapshot averages and early timing](longbias_summary.csv)


## E128 with the learned bias and a single price update

These 3,000-step pairs use the same data, seed, optimizer settings and initial tensors as the bias-only comparison. The shifted router won all four groups with each optimizer on steps 1,001–3,000. Both controls reproduced the original training histories and validation exactly.

| NVFP4 training | Original error | Shifted, three prices | Shifted, one price | Original → combined loss | Combined throughput gain |
|---|---:|---:|---:|---:|---:|
| [AdamW](biasone0.json) | 6.273% | 6.017% | 6.043% | 0.20355 → 0.19528 | +0.72% |
| [Muon plus AdamW](biasone1.json) | 6.547% | 6.279% | 6.269% | 0.20855 → 0.20025 | +0.89% |

With one price update, the total surplus fell by 17–18% relative to the original three-update control. Average repair rounds rose from 6.64 to 7.17 with AdamW and from 6.94 to 7.08 with Muon. The schedule saved two price updates while still enforcing exact quotas. The improvement in error was already visible in the bias-only run.

[Combined validation and sustained timing](biasone_late.csv) · [Per-checkpoint diagnostics](biasone_trajectory.csv)

## E32 under matched precision schedules

E32 uses 16 × 512 tokens, 32 experts and a single global quota pool. The control has five price updates. All three schedules keep five per-sample Sinkhorn iterations. The [524-step controls](econd_summary.csv) reproduced every archived loss, accuracy, gradient norm and validation score for both formats. Each new training history differed from its control. RNG state was checked within each format because the two formats use different stochastic rounding draws.

| Optimizer | Router | MXFP8 update ms | NVFP4 update ms | NVFP4 vs matched MXFP8 | NVFP4 error |
|---|---|---:|---:|---:|---:|
| [AdamW](econd0.json) | Original | 9.643 | 8.035 | 1.2000× | 22.514% |
| | One price | 9.703 | 8.039 | 1.2043× | 22.443% |
| | One price and −2 | 9.655 | 8.069 | 1.1961× | 21.763% |
| [Muon plus AdamW](econd1.json) | Original | 11.269 | 9.715 | 1.1586× | 21.525% |
| | One price | 11.422 | 9.783 | 1.1663× | 21.799% |
| | One price and −2 | 11.427 | 9.786 | 1.1681× | 21.327% |

Keep the original solve on E32. The shifted single-price schedule lost 0.50% with AdamW and 0.77% with Muon for NVFP4. The higher Muon ratio reflects a larger slowdown in MXFP8. Both precisions paid more forward time with the combination. A 19,712-target validation window on one seed is insufficient to choose a new quality policy.

## Experimental entry point

The fixed four-pool router accepts one or three price updates. For the learned offset experiment use a CUDA BalancedRouter with 128 experts, top four, bf16_fp32 affinity, five Sinkhorn iterations, 64 maximum repair rounds and autotuning off. Pass 64 consecutive sequences of length 512 in batch order. Configure the same offset when loading weights. The stored parameter is the learned residual bias. Do not also subtract two from that parameter.

```python
from rtx.experimental_parallel_qb import route

routing = route(router, x.flatten(0, 1), price_steps=1, bias_offset=-2.0)
```

The unchanged defaults are three price updates and no offset. The experimental entry point uses the same hard schedule and scalar transform as the E128 study. Training timings come from the benchmark harness. The callable was separately checked against the reference on fresh graph inputs for exact top-four assignments and exact quotas. Its compiled gate weights and input, gain and bias gradients were checked at both supported pool geometries.

## Direct comparison with MXFP8

All four runs used one price update and the learned bias offset of −2. The 3,000-step comparisons use 98,304,000 tokens per arm, seed 741 and the same 630,784 masked validation targets. Complete training includes forward, backward and optimizer. Each throughput ratio uses the paired groups on steps 1,001–3,000. All eight groups cleared 1.25×.

| Optimizer | MXFP8 → NVFP4 ms | Speed | MXFP8 → NVFP4 loss | MXFP8 → NVFP4 error | Error change |
|---|---:|---:|---:|---:|---:|
| [AdamW](both0.json) | 35.922 → 26.302 | 1.367× | 0.19877 → 0.19528 | 6.195% → 6.043% | −0.152 pp |
| [Muon plus AdamW](both1.json) | 37.162 → 27.646 | 1.344× | 0.19009 → 0.20025 | 5.948% → 6.269% | +0.321 pp |

On the original three-price, zero-offset pooled router, NVFP4 trailed MXFP8 by 0.046 pp with AdamW and 0.445 pp with Muon. The new policy reversed the AdamW result and narrowed the Muon gap by 0.124 pp on this seed. Both formats benefited from the new policy. The matched-token Muon loss gap remains open.

On the smaller regular validation window, NVFP4 at 3,000 steps already had lower error than MXFP8 at 2,500 with both optimizers. Timed training from step 12 took 78.32 versus 89.12 seconds for AdamW and 82.53 versus 92.48 seconds for Muon at those checkpoints. These are observed endpoints at different token counts. Compilation, validation and intergroup pauses are excluded.

The full NVFP4 history and all validation checks reproduced the prior combined runs. The [sustained measurements](both_late.csv) include p50, p95, p99 window timings and allocation deltas. NVFP4 retained about 0.93 GiB less per training arm. [Trajectory](both_trajectory.csv) includes actual cumulative training time. [Initial timings](both_summary.csv) cover 524 steps. The 3,000-step runs compare the benchmark implementations of both policies. The experimental function passed separate graph, quota and gradient checks.

## Three-seed precision comparison

Both formats use a trainable logit gain initialized at 1 and bias starting at −2, with one hard price update. Each model trained for 3,000 updates on 98,304,000 bidirectional masked-byte tokens. The large validation window is fixed across all seeds and contains 630,784 masked targets. The timings include optimizer work. The speed column compares the entire precision stacks and cannot be attributed to the router.

| Optimizer | Seed | NVFP4 vs MXFP8 | MXFP8 error | NVFP4 error | Difference | Difference with both evaluated in MXFP8 |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | [741](both0.json) | 1.367× | 6.195% | 6.043% | −0.152 pp | Unmeasured |
| | [742](m7420.json) | 1.367× | 6.295% | 6.546% | +0.251 pp | +0.207 pp |
| | [743](m7430.json) | 1.366× | 6.380% | 6.544% | +0.164 pp | +0.119 pp |
| Muon plus AdamW | [741](both1.json) | 1.344× | 5.948% | 6.269% | +0.321 pp | Unmeasured |
| | [742](m7421.json) | 1.344× | 6.184% | 6.345% | +0.161 pp | +0.094 pp |
| | [743](m7431.json) | 1.342× | 5.994% | 6.260% | +0.266 pp | +0.196 pp |

- **Throughput** cleared 1.25× in all 24 paired groups. The lowest was 1.340×. NVFP4 reduced mean incremental resident allocation by about 0.93 GiB with either optimizer.
- **Matched data** still favors MXFP8 on average. AdamW mean loss rose from 0.20254 to 0.20543 and error rose by 0.088 pp. Muon mean loss rose from 0.19367 to 0.20183 and error rose by 0.250 pp. Only one of six NVFP4 arms had lower error than its paired MXFP8 arm.
- **Common evaluation** reduced the mean error gap on seeds 742 and 743 from 0.208 to 0.163 pp for AdamW and from 0.214 to 0.145 pp for Muon. All four gaps remained positive. This comparison cannot isolate a particular training operation.
- **Time to a measured score** favored NVFP4 on the small regular validation window in all six pairs. NVFP4 at 3,000 steps had lower error and used less training time than MXFP8 at 2,500. The narrowest margin was 0.038 pp on Muon seed 743. These checkpoints differ in data consumed and time elapsed.

[Timing, memory and validation by seed](precision_seeds.csv) · [Learned parameters by layer](precision_layers.csv) · [741 trajectory](both_trajectory.csv) · [742 trajectory](m742_trajectory.csv) · [743 trajectory](m743_trajectory.csv)

## Router change at fixed NVFP4 precision

The original four-pool router starts its learned bias at zero and runs three hard price updates. The candidate starts at −2 and runs one. Both keep a learned positive gain, five per-sample Sinkhorn steps, and exact quota repair. This is a joint comparison. Only the seed 741 ablation isolates the bias.

| Optimizer | Mean loss, original → candidate | Mean error, original → candidate | Mean error change | Median throughput gain | Faster groups |
|---|---:|---:|---:|---:|---:|
| AdamW | 0.21078 → 0.20543 | 6.503% → 6.378% | −0.125 pp | 0.72% | 12/12 |
| Muon plus AdamW | 0.20764 → 0.20183 | 6.481% → 6.292% | −0.189 pp | 0.75% | 12/12 |

Every paired run had lower loss and error at 3,000 updates. The absolute gain varied by seed. The model used its scalar controls differently across layers. With AdamW, the mean learned gains in model order were 1.18, 1.37, 1.46 and 1.42. The effective biases were −2.20, −2.47, −2.55 and −2.53. These parameters train through the selected gates. The number of price updates is a fixed schedule choice.

[Six matched runs](router_seeds.csv) · [Layer parameters](router_layers.csv) · [Seed 741](biasone_late.csv) · [Seed 742](r742_late.csv) · [Seed 743](r743_late.csv)

### Why E32 behaves differently

E32 at 8K uses 262,144 scores per layer, versus 4,194,304 on E128 at 32K. The fixed cost of one more repair round matters much more at E32. On identical E32 inputs with four pools, [the short and short1 replays](../tuning/summary.csv) changed only the hard price count from three to one. Initialization fell from 28.76 to 20.15 µs on GPU 0 and from 26.77 to 18.56 µs on GPU 1. Mean surplus rose from 1,519 to 2,956 and mean repair rounds rose from 4.61 to 5.11. Total hard decision time rose by 5.73 and 5.66 µs per layer respectively.

The [live E32 comparison](econd_summary.csv) uses one global pool and [shared-expert overlap](../../../masked_e32/stack/concurrent/README.md). Cutting five hard price updates to one and shifting bias added 18 µs to AdamW forward and 56 µs to Muon forward across six layers. Backward changed by about 4 µs either way. The isolated replay explains a mechanism but does not assign a repair count to the live shifted model. Keep the global five-price E32 schedule.

### Separating the speed and learning effects

On [seed 741 with three hard price updates](longbias_late.csv), starting the bias at −2 changed NVFP4 update throughput by −0.13% with AdamW and +0.006% with Muon. Validation error fell by 0.256 and 0.268 percentage points. The [524-step screen with one price update and zero starting bias](cone_summary.csv) improved throughput by 0.76% and 0.87%. The cheaper hard solve accounts for the measured speed benefit. The bias changes the continuous gate values and can improve validation even when the solve takes the same time.

For E32 the [AdamW](econd0.json) and [Muon](econd1.json) comparisons at a fixed one-price schedule gave −0.41% and +0.04% when adding the bias. Those paired ratios compare nv_one_side_count with nv_offset_one_side_count. No E32 bias-only comparison at five prices was run.
