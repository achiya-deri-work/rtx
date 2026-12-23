# Interim findings from the joint mutation cohort

[Snapshot](interaction_snapshot.json) · [Experiment design](interaction_cohort.md) · [Analysis](../benchmarks/analyze_interactions.py)

On 22 December 2026, 169 device/model/effort runs covered 90 models. The snapshot includes 3,795 component trials, 3,476 timing-eligible trials and 2,542 separate attention measurements. Ten fused models have separate component records below. The campaign is ongoing. The figures include all splits, including the provisional test split. Use fresh evaluation workloads for decisions informed by these results.

## Which groups merit a targeted trial?

Of 542 grouped proposals, 507 had eligible parent and child timings. The first screen requires parent latency divided by candidate latency above 1.02. The last column also requires selection as session winner and at least two complete finalist rounds against that same parent, each over 1.02. Only 33 winners had eligible paired evidence against that parent. A missing comparison provides no evidence of a loss.

| Component | Eligible | First screen | Selected | Passed both screens |
|---|---:|---:|---:|---:|
| Routing | 142 | 10 | 12 | 3 |
| Routed experts | 131 | 2 | 8 | 0 |
| Dense and shared MLP | 234 | 2 | 17 | 1 |
| Total | 507 | 14 | 37 | 4 |

The strongest repeated proposal switched routing metadata from Torch to CuTe at 256 threads. Models 37 and 43 both ran on the same 5090. They differed in tokens, experts and top-k. The two other successful proposals are individual leads.

| Model | Component change | Round 1 | Round 2 |
|---|---|---:|---:|
| 37 | CuTe metadata, 256 threads | 1.051× | 1.051× |
| 43 | CuTe metadata, 256 threads | 1.100× | 1.057× |
| 63 | Quota cache 16 to 0, threads 256 to 128 | 1.028× | 1.021× |
| 93 | Recompute quantization vector 2, 16 warps | 1.051× | 1.054× |

These are component timings. The metadata thread count is inactive in Torch, so isolate the backend change by testing Torch against CuTe at 128, 256 and 512 threads with the same transport and hard selection. Sampling only four-way comparisons with distinct IDs would exclude this case.

## Interaction evidence

81 of 95 independently sampled follow-up contrasts had four distinct schedules and eight eligible measurements. In 31 the joint latency beat the additive prediction. Seven beat the fastest of the seed and both singles by over 1.02× using the two measurements per arm combined. Only two cleared 1.01× in both orders and none cleared 1.02× in both. The two passes share one search environment. A second device or independent session would add stronger evidence. These follow-ups sample legal pairs around selected configurations. They do not directly test the four successful mutations above.

Prioritize reverse ablation of winners. For two independent edits compare parent, A, B and AB. For conditional knobs compare the legal branch alternatives. For triples first drop each edit from the winning recipe and test the remaining legal schedules. Keep a smaller random sample to estimate the hit rate outside the selected winners.

## Where to spend trials

| Family | 8 to 16 trials, gains above 1.02× | 16 to 32 trials, gains above 1.02× |
|---|---:|---:|
| Routing | 10/29 | 4/8 |
| Experts | 15/28 | 5/24 |
| Dense and shared MLP | 0/41 | 3/34 |

These compare the fastest eligible observations inside searches that reached both limits. Longer searches have more opportunities for a lucky timing. A prefix excludes finalist confirmation, setup and the impact of stopping early. Test moving MLP exploration to experts and routing at equal wall time before changing budgets.

For exact changes of expert movement threads, the session median favored 64 over 128 in 0/25 sessions. Moving from 128 to 256 won 18/24 with median 1.006×. Prefer testing 256 before 64. In attention, only 1/105 projection finalist records exceeded 1.02× paired with all four timing groups over 1.01×. Core trials cleared that screen in 154/1,320 records. The stages have different baselines. Consider screening projection work more selectively.

## Fused schedule evidence

The fused norm MLP path writes winner metadata instead of ordinary observation journals. The collector therefore rejected its full-block records. The separate supplement recovers 119 candidate comparisons in 18 searches across all ten missing models. In the [schedule builder](../rtx/_rms_mlp.py), plan 1 changes the GEMM schedule to ping-pong at the same four-warp norm setting as plan 0. Median speedup across models after taking the median across efforts per model was 1.160×. All four timing groups favored plan 1 in 14/18 searches. The recorded maximum relative error for this comparison was zero in every search. These results qualify only the measured fused component.

## Refresh

Run the analyzer against the local collection. It reads one consistent SQLite snapshot. The optional supplement reads fused winner JSONs in the worker caches and downloaded copies in the separate fused_components folder. It never adds incomplete block results to the index.

```bash
root=autotune_logs/interaction-1222-40f6
python -m benchmarks.analyze_interactions "$root/dataset.sqlite" --fused-root "$root" > "$root/analysis.json"
```
