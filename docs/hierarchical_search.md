# Hierarchical FFN search

**Keep the existing policy as the default.** The conditional model concentrated useful mutations near the top of the list. The matched RTX 5090 panel did not establish a layer speedup. Use the opt-in to experiment with search allocation and cold-start cost.

```python
import rtx

policy = rtx.AutotunePolicy.preset(
    "balanced",
    hierarchical_search=True,
    allow_bf16_dw=False,
    finalist_rounds=2,
)
```

Pass this as the layer's `tuning_policy`. The two final options reproduce the study's precision and confirmation settings. Existing policies retain their evidence identity. Opting in separates residual journals and effort evidence. The policy does not change the arithmetic, activation-saving contract, kernel ABI or caller's compile mode.

## What runs

The opt-in covers progressive mixed SM120 training searches of at least eight trials with the standard opening settings. It covers MXFP8 SiLU MLPs with matching input/output widths and recomputed or MXFP8 saved state, regular single-pool recomputed balanced experts, and flat unpadded routers up to 128 experts and top-8. Explicit priors and custom opening settings retain their own paths. The existing learned opening keeps its RTX 5090 scope. Other SM120 devices start from the adapter portfolio. The live comparison below covers the 5090 only.

1. **Backend competition.** The [planner](../rtx/autotune/_hierarchy.py) keeps one representative per distinct legal path in the available portfolio. It distinguishes gate/down backend pairs, expert execution and input preparation, and routing metadata and quota backends. It deduplicates schedules and checks extra seeds for serialization round trips. First-hit budgets remain soft. Up to ten opening trials compete for the available time, and on-chip expert trials wait until eight attempts. Coverage is bounded by the portfolio, legality, trial cap and available time.
2. **Measured refinement.** After representatives, favor paths within 3% of the fastest eligible time, balancing the number of probes among them. Keep learned order inside each path. Below 120 seconds, defer hybrid projections when one pure implementation costs over 1.5× the other or failed a stable early screen against the eligible alternative. Screens never supply a winning latency. The experimental cooperative MLP path requires at least 120 seconds and fewer than 2²⁴ input elements in this policy. The same admission check applies to speculative compilation.
3. **Conditional mutations.** [Train](../benchmarks/conditional_prior.py) grouped move statistics from eligible comparisons within the same execution path. The [runtime](../rtx/autotune/_conditional.py) estimates wins and losses relative to the parent and separate wins against all simpler controls. Sparse counts borrow strength from broader groups, with 16 prior observations per level. Condition on family, edit group, active backend, saved state and row count below or above 4,096. Rank by parent win probability plus joint win probability minus one tenth of loss probability. Leave a quarter of draws randomized in expectation. A grouped incumbent gaining at least 1.5% can spend later group slots measuring unseen legal leave-one-out controls. Recheck IDs after deserialization. The prior cannot publish a winner.
4. **Selective extra trials.** At 48 attempts and every eight thereafter, require at least six earlier and four recent eligible measurements, two timings within 0.5% of the best, and less than 0.5% improvement in the last 16 attempts. Skip this stop for fewer than 4,096 rows and for MLP hidden widths below the input width. The existing confirmation and deployment checks still run.
5. **Repeatable proposals and confirmation.** [Search stability](search_stability.md) covers chronological parent ordering within 1.5% timing bands, per-strategy random streams and the saved MXFP8 MLP controls. With paired confirmation enabled, the fastest challenger always gets measured. Saved MXFP8 MLPs reserve the second challenger slot for an early competitive schedule when available. The confirmation and deployment margins still apply.
6. **Flat routing controls.** The [routing follow-up](routing_selection.md) protects the original three controls on ranked flat routers and tests cached column geometries in both directions. Extra structural backends move behind the ranked candidates. The ten-slot cap still applies.

## Original study evidence

The measurements below predate the repeatability changes. See the [follow-up measurements](search_stability.json) for the revised search.

[Measurements and per-session replay](hierarchical_search.json) · [Collection and reverse ablations](interaction_six_hour.md)

The [conditional artifact](../rtx/autotune/artifacts/ffn/conditional_v1.json) used 1,902 within-backend training comparisons plus the training split of the factorial experiments. In the following table a win means at least 1.015× over the parent. Rankings compare recorded candidates retrospectively. They do not predict the speedup of a new search.

| Split | Wins / trials | Wins / top quarter | Family-only Brier score | Conditional Brier score |
|---|---:|---:|---:|---:|
| Validation | 9 / 208 | 6 / 52 | 0.03915 | 0.03764 |
| Test | 7 / 212 | 6 / 53 | 0.02964 | 0.02835 |

The first stopping rule, checking only recent progress from trial 32, would have missed 27 gains of 1.5% or more. The revised retrospective replay shortened 35 of 125 historical extensive searches with more than 32 trials. It skipped 508 trials worth 462.9 of 9,602.2 recorded evaluation seconds. One validation session missed a 1.72% gain. The estimate holds the historical proposal sequence fixed. It excludes setup, overlap, and changes to final confirmation. The rule was revised after examining historical results, so this is a diagnostic.

### Matched compiled layer measurements

Each pair used the same physical RTX 5090, synthetic inputs, Torch 2.15.0+cu132, CuTe DSL 4.9, seed 83471 and a fresh cache per arm. The baseline includes the previous learned opening. We reloaded the winners in another process, checked four batches and timed compiled forward and backward via graph replay in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps. Ratios above one favor the opt-in. Cold times include setup and worker shutdown. The balanced cap is 16 trials and 30 seconds per search, with multiple components for a sparse layer.

| Case | Workload, rows × width × hidden | Cold seconds, current → opt-in | Replay ratio | Decision |
|---|---|---:|---:|---|
| 1 | MoE 32 top-2, 10752 × 512 × 128 | 40.21 → 41.23 | 0.988× | Inconclusive |
| 2 | MoE 96 top-4, 7680 × 1536 × 128 | 41.49 → 40.87 | 1.003× | Inconclusive |
| 4 | Saved MLP, 7680 × 1024 × 2944 | 23.35 → 22.60 | 1.002× | Identical winner |
| 7 | Recompute MLP, 7680 × 2048 × 4352 | 24.18 → 25.48 | 0.999× | Identical winner |
| 8 | Recompute MLP, 12288 × 2048 × 6016 | 28.40 → 28.74 | 1.000× | Identical winner |
| 11 | Saved MLP, 13824 × 1024 × 3840 | 27.16 → 26.23 | 1.000× | Inconclusive |

This table combines the original panel with targeted reruns for 7 and 8. The original 7 spent 39 seconds on one cooperative probe and lost at 0.916×. The original 8 was interrupted after over three minutes in that probe. No completed replay exists for that attempt. Deferring cooperative compilation recovered 7. Case 8 still lost at 0.981× before deferring hybrid schedules following a stable screen. The table uses the subsequent replay. The largest per-tensor relative L2 difference in these six comparisons was 0.317%. No hard routing assignments changed. These are synthetic training components and do not measure convergence.

### Extensive search

For case 4 with 64 trials and 180 seconds available, the current tuner took 56.33 seconds. The new search stopped at 48 trials and took 43.37 seconds. Its deployed winner ran at **0.967×** the current tuner's speed. The baseline winner came from trial 47. Both the mutation sequence and stopping differed.

In a separate comparison both arms used hierarchical search, with stopping disabled in the control. Both reached 64 trials in 51.76 and 51.83 seconds. The adaptive run improved enough to continue and its deployed schedule ran 1.034× as fast. Since neither arm stopped, this difference demonstrates run-to-run variability. On the control's recorded prefix the rule would have stopped at 48. The best eligible trial stayed at 1.2724 ms through 64. On the adaptive prefix the best time improved from 1.2328 ms at 48 to 1.2258 ms at 64. These observations do not isolate the cause of the earlier slowdown.

### Reproduction

The local collection and isolated benchmark roots are below. The JSON retains the device and source fingerprints, block measurements, search winners, admission counts and traces. Use the matching snapshots for the original runs. The final policy also excludes the very wide cooperative path at extensive effort. This last exclusion was tested on CPU and prevents a repeat of the interrupted compile.

```bash
B=autotune_logs/interaction-1223-6h-MM2uJi
H=autotune_logs/hierarchy-1223-ytYy
python -m benchmarks.conditional_prior "$B/dataset.sqlite" /tmp/conditional.json
cmp /tmp/conditional.json rtx/autotune/artifacts/ffn/conditional_v1.json
python -m benchmarks.hierarchy_study "$B/dataset.sqlite" /tmp/hierarchy.json \
  --root "$H" --ids 1 2 4 7 11 \
  --admission-root "$H/admission" --admission-ids 7 8 4 \
  --guard-root "$H/guard" --depth-root "$H/depth"
```

For a new paired run copy the appropriate panel to a fresh folder, set `CUDA_VISIBLE_DEVICES` to one idle device and run each arm in a fresh process. For example, for case 7 on the second 5090 use the following.

```bash
R=$(mktemp -d)
cp "$H/admission/panel.json" "$R/"
for arm in current quality replay
do
  CUDA_VISIBLE_DEVICES=1 python -m benchmarks.quality_promotion "$R" 7 "$arm" --integrated
done
```
