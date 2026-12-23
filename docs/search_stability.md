# FFN search stability on RTX 5090

The repeated saved MLP selected the same deployed schedule on three cold searches. The previous three searches selected three schedules. Keep `hierarchical_search=True` opt-in. The result covers one repeated shape and three controls. [Machine-readable measurements](search_stability.json) include trial IDs, confirmation times, deployment IDs, per-block timings, numerical comparisons and a retrospective risk audit.

## What repeated

| Same-seed search metric | Previous hierarchy | Revised hierarchy |
|---|---:|---:|
| Identical prefix, median of three pairs | 17 | 17 |
| Shared candidates within common budget, median | 47.9% | 91.7% |
| Distinct deployed schedules in three searches | 3 | 1 |

The first divergence still occurs at a random proposal in two pairs. The improvement comes from recovering the same candidates after divergence. The three revised pairs shared 44, 44 and 48 schedules out of 48. Each run measured the eventual winner at trial 6 and continued through 48. The current default found its own winner at trial 55 of 64.

## Compiled forward and backward versus the current default

| FFN rows × width × hidden | Cold seconds, default → revised | Replay ms, default → revised | Speedup | Result |
|---|---:|---:|---:|---|
| Saved MXFP8, 7,680 × 1,024 × 2,944 | 56.76 → 51.45 | 1.277 → 1.251 | 1.0209× | Won all three comparisons |
| Saved MXFP8, 13,824 × 1,024 × 3,840 | 27.09 → 29.32 | 3.139 → 3.095 | 1.0136× | Below threshold |
| Recompute, 7,680 × 2,048 × 4,352 | 24.28 → 23.59 | 4.172 → 4.175 | 0.9990× | Identical schedule |
| MoE, 10,752 × 512 × 128, 32 experts, top-2 | 39.65 → 40.87 | 0.773 → 0.782 | 0.9886× | Consistent small slowdown |

The first row shows medians over three comparisons at extensive effort. Speedups were 1.0208×, 1.0219× and 1.0209×, with all 12 block ratios above one. The other rows used balanced effort. The larger saved MLP reduced incremental peak allocation by 29.84 MiB. MoE used 0.73 MiB more, with unchanged expert and affinity schedules and a different routing schedule. The other peaks were unchanged. Maximum relative L2 discrepancies were 0.0073% or less on dense layers and 0.1621% on MoE. No hard expert assignments changed.

## Why the proposals changed

Three older searches on the same 5090 had the same serialized random generator state after trial 17. Each had the same eight fast candidates in a different order. The random strategy selected by position, so timing noise changed the next parent. Subsequent mutations could consume different numbers of random draws.

In the opt-in search, eligible parents are sorted into bands within 1.5% of the fastest remaining observation. Journal order breaks ties within each band. A 1.01 ms candidate can sit next to a 1.00 ms candidate, but it cannot pull a 1.02 ms candidate into that band. Random draws depend on the seed, strategy and persisted proposal count. The compile preview uses the same mapping without advancing the live search. Measured times still drive scheduling, stopping and eligibility. This allows genuinely different searches when timing moves across a threshold.

For saved MXFP8 MLPs with a legal prepared gate-gradient control, the opening compares vector packing for both paths, an unsplit gate weight gradient and their combination. The combined control goes first. In an intermediate experiment, testing the individual changes first made the next grouped parent sensitive to the 1.5% boundary. The median identical prefix fell to 11 and three different schedules won. Moving the combined control earlier and revising finalist selection were evaluated together.

With paired confirmation enabled, the incumbent and fastest eligible challenger keep their slots. For saved MXFP8 MLPs the second challenger is the earliest other eligible candidate within 1.5% of the fastest challenger, falling back to the runner-up. Other paths keep the runner-up. Both challengers must independently beat a valid incumbent in every leg and clear the median margin to qualify for a tie. The earlier challenger can win a tie only if it is within the margin of the best paired challenger in every leg. The study used a 0.5% promotion margin. The final deployment check runs independently. The graph cache stays capped at three.

## Retrospective risk

The [six-hour collection](interaction_six_hour.md) contains 1,774 searches across dense MLPs, experts and routing. The audit used 594 with at least four eligible candidates, complete reliable confirmation and exactly the expected historical finalists. Applying early nomination to all of them would have changed 231 comparisons and excluded 78 previous winners. In seven cases the excluded winner beat the retained fastest challenger in every confirmation leg by a median of at least 1.5%. Four involved recompute MLPs and three involved routing.

For saved MXFP8 MLPs, nominations changed in 35 of 59 comparisons and excluded 10 previous winners. None of the ten met that material-loss criterion. The logs cannot tell us how an unmeasured replacement would have performed. This audit informed the scope, so it does not provide independent validation.

## Measurement and replay

Each comparison used one physical RTX 5090, the same synthetic inputs and weights, seed 83471 for search, Torch 2.15 with CUDA 13.2 and CuTe DSL 4.9. The repeated shape used one frozen default winner, three independent opt-in searches and a fresh paired replay for each. This isolates variation in opt-in search. It does not estimate the variation of the default tuner. Other shapes ran once on the second 5090. The exercise revisited known workloads.

Each replay reloaded the actual winners and captured compiled forward and backward. Checks include four input batches, outputs, input and parameter gradients, a fresh execution and hard MoE assignments. A timing win requires median default time divided by opt-in time of at least 1.015 with all four ratios above one. An identical deployed schedule takes precedence over a timing difference.

The original short warmup allowed an 8–10% slowdown partway through some blocks. This interacted with launch order. The follow-up uses a target of 320 ms of alternating warmup before each block and preserves the sequence ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. The additional matched-position statistic compares observations at the same position across adjacent mirrored blocks and takes the geometric mean. It does not change the win rule.

The benchmark snapshot predates the final restriction of early nomination to saved MXFP8 MLPs. The audit reconstructs the finalist sets for the narrower policy and compares them with the recorded sets. All seven sets matched. The stored board hashes identify physical devices. The panel's board field is a scheduling hint.

Recreate the report from the local run directories using the following command.

```bash
U=autotune_logs/stable-1223-A6n3/final
H=autotune_logs/hierarchy-1223-ytYy
B=autotune_logs/interaction-1223-6h-MM2uJi
python -m benchmarks.search_stability /tmp/stability.json "$U/d" "$U/e" "$U/f" \
  --index 4 --other 11 7 1 --prior "$H/admission" "$H/depth" --dataset "$B/dataset.sqlite"
```

For a new run use a fresh directory with a copy of the admission panel, run the two cold arms via [the paired FFN harness](hierarchical_search.md) and pass `--warmup-ms 320` only to its `replay` command. Run each repeat on the same device. The historical comparison uses a full-depth control that disables the plateau stop in one older search. Each pair is truncated to the shorter search for both prefix and overlap calculations.
