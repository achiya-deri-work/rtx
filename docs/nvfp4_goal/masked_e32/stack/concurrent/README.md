# Overlapping the E32 shared expert with hard routing

**NVFP4 full updates gained 1.33–2.07% over the previous NVFP4 schedule.** MXFP8 gained 1.02–1.39% with the same changes. All 16 paired timing groups per precision favored the combined schedule. The remaining gap to 1.25× at the new MXFP8 times is 0.40–0.42 ms per update on AdamW and 0.80–0.82 ms on Muon.

| 8K complete update | MXFP8 ms before → after | NVFP4 ms before → after | NVFP4 gain | NVFP4 / MXFP8 after |
|---|---:|---:|---:|---:|
| [AdamW A](ecombine0.json) | 9.818 → 9.689 | 8.310 → 8.174 | 1.72% | 1.1863× |
| [AdamW B](erepeat0.json) | 9.826 → 9.692 | 8.323 → 8.156 | 2.07% | 1.1894× |
| [Muon A](ecombine1.json) | 11.433 → 11.307 | 9.987 → 9.841 | 1.47% | 1.1474× |
| [Muon B](erepeat1.json) | 11.417 → 11.307 | 9.982 → 9.867 | 1.33% | 1.1466× |

A and B reverse setup and measurement order on each GPU. Times are pooled wall medians. Speedups use the four paired groups. Each comparison starts from seed 741 and covers 524 updates of the 49.1M bidirectional model. Across the two orders, both optimizers and both precisions, every candidate reproduced its own precision's archived training readings and validation scores. RNG and optimizer state matched the corresponding live control at all five checks. The [difference in learning between precisions](../../../masked_penalty.md) remains. These are opt-in experiments on two HOME RTX 5090s.

## What helped

1. Launch pooled hard routing on a side stream as soon as per-sample Sinkhorn has finished. Run the independent H512 shared SiTU on the current stream. Join before computing the routed branch. The NVFP4 branch now pays for a separate pack of the shared input. The saved time covers this cost.
2. Replace two contended scatter-adds per layer with [CuTe counters](../../../../../rtx/kernels/routing_counts.py). The initial load count and the final capacity check still independently read the assignments. At 8K the [GPU 1 sweep](ecount1.json) found several similar schedules. We used 512 threads and two items per thread because this schedule was within 0.01 µs of the best at 8K and won at 16K. It took 2.08 µs at 8K including initialization in isolated graph replay. The direct ballot alternative took at least 3.78 µs. See the [GPU 0 replication](ecount0.json) for transfer.

The [eight-arm screen on AdamW](eroutes0.json) and [Muon](eroutes1.json) compared the original schedules, both launch orders and two extra NVFP4 options that prepacked both routed weight layouts during assignment. Routing first beat the original in all eight NVFP4 groups. Preparing both banks then scattering separately was slower than leaving that work in the existing grid. Keep routing first as the simpler experimental choice. The small differences between launch orders give little reason to add a long search for this shape. A different shared width or router duration could change the choice.

## Measured timeline

Mean microseconds per update in separate Nsight Systems graph replays. There are six blocks per update and 12 updates per trace. Every matched replay used the same repair round count. Product overlap measures kernel intersections. Elapsed time includes contention, launches and gaps, so these columns cannot be added to predict a speedup.

| GPU and precision | Sinkhorn through expert output, previous → combined | Product overlap with router, previous → combined | Counting kernel busy time, previous → combined |
|---|---:|---:|---:|
| 0 AdamW MXFP8 | 2,202 → 2,021 | 0 → 71 | 96 → 11 |
| 0 AdamW NVFP4 | 1,882 → 1,735 | 0 → 79 | 95 → 11 |
| 1 Muon MXFP8 | 2,073 → 1,907 | 0 → 68 | 92 → 11 |
| 1 Muon NVFP4 | 1,799 → 1,645 | 0 → 82 | 93 → 11 |

| NVFP4 backward preparation, µs per update | Routed experts | Shared expert | QKV | O |
|---|---:|---:|---:|---:|
| AdamW on GPU 0 | 461 | 264 | 164 | 93 |
| Muon on GPU 1 | 439 | 255 | 182 | 91 |

The revised NVFP4 traces attribute 982 and 967 µs per update to backward preparation and SiTU derivatives. The identified NVFP4 product kernels account for 1,200 and 1,160 µs, including fused gate work. Reducing preparation alone would require saving a large fraction of the entire category. Every 100 µs saved equally in both formats closes just 20 µs of the remaining gap at a 1.25× target.

[Timing windows and percentiles](updates.csv) · [Step profiles](profile.csv) · [Reproduction and measurement definitions](protocol.md) · [Previous schedule](../products/README.md)
