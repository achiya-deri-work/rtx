# Concurrent balancing of fixed-length samples

[Timing and assignments](summary.csv) · [Original phase profiles](../README.md) · [Experiment protocol](protocol.md)

All experiments retain per-sample Sinkhorn and the same global expert GEMMs. Each pool owns its own dual prices and integer quotas. The grids cover all pools in parallel. They share one device loop, so the slowest pool determines how many rounds run. A completed pool has no surplus and cannot move a token. Only local expert IDs reach the normal routing metadata path.

With length 512, top four and S samples per pool, each expert receives 2,048 S / E assignments in that pool. E32 at 16 samples and E128 at 64 both have 1,024 assignments per expert in total. The four-pool choice gives exactly 256 assignments per expert per pool with no padding. Balance is exact. Maximizing total routing score is still a heuristic.

## Training and recommendation

[Validation curves](learning/index.html) · [Larger validation window](learning/final.csv) · [Initial 524 steps](screens.csv) · [E128 update breakdown](training/updates.csv) · [Schedule sweep](tuning/summary.csv)

## Validation at 3,000 updates

Use four pools as an E128 throughput option. [One price update with a learned bias offset](conditioning/README.md) improved the original pooled NVFP4 throughput by another 0.72–0.89% at lower validation error on seed 741. They won all 16 timing groups across the four E128 comparisons. With NVFP4 and Muon, choose global routing if the matched-step quality penalty matters. Keep global routing for E32. The isolated speedup did not carry through the shared-expert overlap schedule.

Each pair trained from identical initialization on the same masked bytes. E128 saw 98.30 million input tokens per arm and E32 saw 24.58 million. The main columns below use the larger, separate validation window of 128 batches, covering 630,784 targets on E128 and 157,696 on E32. The last error column gives the change on the original 16 batches. Positive changes mean more masked byte errors with pooling. Speed compares complete pooled updates to global within each precision on steps 1,001–3,000. Muon denotes Muon plus AdamW.

| Model | Format | Optimizer | Loss global → pooled | Error global → pooled | Δ pp | Original Δ pp | Speed |
|---|---|---|---:|---:|---:|---:|---:|
| E128 | NVFP4 | AdamW | 0.20308 → 0.20355 | 6.251% → 6.273% | +0.022 | +0.019 | 1.0462× |
| E128 | NVFP4 | Muon | 0.20480 → 0.20855 | 6.392% → 6.547% | +0.155 | +0.081 | 1.0486× |
| E128 | MXFP8 | AdamW | 0.20723 → 0.20091 | 6.428% → 6.227% | -0.201 | -0.249 | 1.0336× |
| E128 | MXFP8 | Muon | 0.19646 → 0.19579 | 6.143% → 6.102% | -0.041 | +0.044 | 1.0362× |
| E32 | NVFP4 | AdamW | 0.36285 → 0.35620 | 11.124% → 10.846% | -0.278 | -0.223 | 0.9984× |
| E32 | NVFP4 | Muon | 0.33596 → 0.34047 | 10.276% → 10.454% | +0.178 | +0.198 | 0.9945× |
| E32 | MXFP8 | AdamW | 0.35192 → 0.35122 | 10.783% → 10.745% | -0.038 | -0.137 | 1.0011× |
| E32 | MXFP8 | Muon | 0.32890 → 0.33334 | 10.071% → 10.186% | +0.115 | -0.274 | 1.0005× |

Pooling increased NVFP4 Muon error on both models and both validation windows. With MXFP8 Muon the sign flipped between windows on each model. Only seed 741 was tested. The unchanged 524-step prefix matched the original training metrics and validation exactly for every arm. The larger window addresses evaluation noise but cannot establish variation between training seeds.

[Learned logit conditioning](conditioning/README.md) tests additional normalization, gain and bias before Sinkhorn and checks how many price updates the resulting assignments need.

## Schedule selection

The four-pool schedule uses three price updates, direct quota bins with 2,048 keys per segment and a deterministic offset on repair priorities. The offset disperses simultaneous requests to the same destination. The soft transport, gate values for a fixed assignment and backward rule stay unchanged. All five per-sample Sinkhorn iterations remain in place. The original router remains the default.

| Workload | Global µs | Tuned µs | Hard decision speed | Changed pairs | Mean selected mass |
|---|---:|---:|---:|---:|---:|
| E128, offset up to 0.05 | 896 / 862 | 410 / 392 | 2.184–2.201× | 31.37% | 0.24226 → 0.24041 |
| E32, offset up to 0.10 | 143 / 138 | 127 / 123 | 1.123–1.124× | 9.56% | 0.97170 → 0.96926 |

At E128, initial surplus rose from 19,376 to 24,188 while the mean repair count fell from 12.00 to 7.33. Applying the offset only after three repair rounds kept changes to 22.81% and gave 1.66–1.67× hard decision speed. Pooling alone with five price updates changed 19.59% and gave 1.11×. Only plain and fully tuned pooling were tested in the model.

The fraction of selected pairs that change fell as the original models trained. At steps 44, 268 and 524, E128 replay changed 33.0%, 32.0% and 29.2% of pairs. E32 replay changed 12.1%, 9.0% and 7.5%. These are matched inputs from one training history per shape. Comparing assignments from two independently evolving models would also include changes in their weights. No assignment snapshots were collected after step 524.

In the initial screen, E128 complete updates improved by 6.00% and 6.65% with NVFP4 and 3.85% and 4.58% with MXFP8. Plain pooling alone gave 2.05% and 0.91% with NVFP4. E32 complete updates with concurrent shared SiTU were within 0.3% of global in all four comparisons. The isolated E32 saving did not yield a measurable training gain.

Use the [experimental entry point](../../../../rtx/experimental_parallel_qb.py) with a fixed CUDA BalancedRouter, top four, five Sinkhorn steps, a repair budget of 64 and autotuning off. Input is a flat matrix in sample order. The function returns the standard BalancedRouting tuple. Use 64 × 512 rows at E128 or 16 × 512 rows at E32. Warm on the target CUDA stream before manual capture.

```python
from rtx.experimental_parallel_qb import route

routing = route(router, x.flatten(0, 1))  # x has shape [batch, 512, hidden]
```

## Hard routing replay

All times include five quantile balancing iterations, hard selection, conditional repair and output ID conversion. Each pair of numbers gives GPU 0 and GPU 1 in microseconds per layer. Both boards replay the same scores. The speed column compares each policy to one pool using the new selector and the same bounded tie arithmetic.

| Model | Pools | Samples per pool | GPU 0 µs | GPU 1 µs | Speed | Mean rounds | Assignments changed |
|---|---:|---:|---:|---:|---:|---:|---:|
| E32 | 1 | 16 | 142.9 | 138.2 | 1.000× | 4.06 | 0% |
| E32 | 2 | 8 | 137.9 | 135.0 | 1.024–1.036× | 4.28 | 4.48% |
| E32 | 4 | 4 | 139.0 | 134.1 | 1.028–1.031× | 4.39 | 6.72% |
| E32 | 8 | 2 | 139.8 | 135.6 | 1.019–1.022× | 4.61 | 8.79% |
| E32 | 16 | 1 | 145.8 | 141.5 | 0.976–0.980× | 5.06 | 11.46% |
| E128 | 1 | 64 | 888.9 | 860.3 | 1.000× | 12.00 | 0% |
| E128 | 2 | 32 | 895.9 | 866.4 | 0.992–0.993× | 13.00 | 15.02% |
| E128 | 4 | 16 | 796.7 | 772.7 | 1.113–1.115× | 13.25 | 19.59% |
| E128 | 8 | 8 | 841.2 | 808.4 | 1.056–1.064× | 13.75 | 24.23% |
| E128 | 16 | 4 | 981.3 | 942.2 | 0.906–0.909× | 15.33 | 30.10% |
| E128 | 32 | 2 | 1,192.7 | 1,149.7 | 0.745–0.748× | 15.75 | 37.78% |

E128 four pools beat global in all eight groups. Mean selected post-Sinkhorn mass decreased from 0.242257 to 0.241937, about 0.13%. Changed assignments count the fraction of selected experts absent from the other top-four set for that token. Slot permutations do not count. Scores describe frozen inputs and cannot establish learning quality.

E128 saved 87.6–92.2 µs per layer. An isolated replay of initialization on the last snapshot saved about 16 µs. The rest is consistent with cheaper repair rounds despite the extra iterations. At 32 pools initial surplus increased from 19,376 to 23,678, and the number of quota segments increased from 128 to 4,096.

## Independent changes

A warp first tries four unsigned maximum reductions. Ties among relevant winners and signed zeros use the original sort. If none of a token's current experts has surplus, the token cannot contribute a move, so its warp emits only invalid proposals. The new selector alone improved global E128 by 1.111–1.114×. Together with four pools it reached 1.238–1.243× over the original single-pool selector at matched tie arithmetic.

The [tie audit](audittie.json) first diverged at token index 23,729, exactly where 90,501 times the token index crosses the signed 32-bit limit. On two E128 global snapshots, eager Torch and compiled training differed in 17 and 32 initial slots. The resulting repaired assignments differed in 51 and 69 slots. Holding the tie perturbation fixed eliminated the initial differences. Holding initial IDs fixed eliminated the repair differences. The experimental bounded hash uses the congruent coefficient −14,228 modulo 104,729. The public router and archived training results remain unchanged.
