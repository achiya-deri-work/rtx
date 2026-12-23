# Joint mutations and the 100-model tuning cohort

See [interim findings](interaction_findings.md) for the first controlled comparisons and replayable analysis.

## Search policy

Progressive effort presets enable `grouped_mutations=True`. The [group definitions](../rtx/autotune/interactions.py) describe two or three related settings. A rule expands against one adapter and component at a time. For example, the scale-recycling rule requires consumer staging, two or more buffers and staged recycling. Rules also cover tile size and pipeline depth, register allocation, operand reuse, fused GLU preparation, gradient schedules and routing reductions. The adapter owns shape, resource and numerical constraints. Attention uses its separate search over panel, projection and CuTe forward/backward schedules.

The grouped strategy starts from the fastest eligible observation in the current context. It applies all edits before testing legality. Omitting each edit in turn identifies inactive or overwritten settings. At least two edits must affect the final schedule. An illegal partial schedule can still lead to a legal complete proposal. The journal records the parent, edits and configuration IDs obtained by removing each effective edit. A null ID marks an illegal ablation. Those IDs alone carry no measurement.

The initial proposals and paired confirmation reserve keep priority. By 8, 16, 32 and 64 trials the scheduler allows up to 1, 3, 6 and 10 grouped evaluations respectively. Each request samples at most 32 combinations. Search can finish before reaching a milestone. The cap includes the grouped trials. The schedule preserves deterministic budget extensions given the same timing evidence. Use `rtx.AutotunePolicy.preset("balanced", grouped_mutations=False)` for an independent control with the earlier search policy. Keep separate winner roots for comparisons. Disabling exploration or using legacy search also disables grouped proposals.

## Workloads

[The collector](../benchmarks/interaction_cohort.py) runs one representative training block per model. Inputs and upstream gradients are synthetic. Each search uses the production first-hit path with BF16 residuals, RMSNorm, RoPE, MXFP8 attention, and dense SwiGLU or balanced MXFP8 experts. The recipes include BF16 or MXFP8 attention projections, recomputed or saved dense activations, and residual fusion. The same-plan check compares a captured compiled graph against fresh compiled execution on two new batches. It checks output, input gradient and every parameter gradient at 1% relative L2. Per-family evaluation has its own numerical gates. This suite measures schedule discovery and block replay. It does not establish model convergence, full-stack throughput or cross-plan route equivalence.

| Axis | Coverage |
|---|---|
| Architecture | 50 dense, 50 MoE with 8–64 experts and top-2/4/6 |
| Attention | 50 causal, 50 bidirectional, 50 MHA and 50 GQA |
| Head size | 70 at 64, 30 at 128 |
| Pack | 49 mixed-length, 51 uniform, 1,024–16,384 total tokens |
| Width | 256, 512, 768, 1,024, 1,536, 2,048 |
| Search | 112 Quick, 112 Balanced, 112 Thorough and 40 Extensive launches |

All four devices run the first four models. Each 5090 adds 32 distinct models and each laptop adds 16 smaller ones. Every device/model pair receives an independent cold search at the first three efforts. Extensive covers the shared anchors and a subset of the rest. The 376 searches use separate runtime winner directories and share compiler caches per GPU. Effort order rotates across shapes. The random seed for search is fixed per model. Workload distribution differs by device, so compare devices on the common anchors first.

Thorough and Extensive also attempt a legal two-factor probe after each compatible search. The four arms are the selected configuration, A alone, B alone and AB. All must have different IDs. The evaluator measures one randomized permutation and its reverse. Probes cannot promote candidates or contribute to the search history. They add startup work and may warm later compiler caches. An unavailable or invalid comparison supplies no interaction target.

## Collect and index

On each idle device with the RTX environment active, use a unique device label from `5090-0`, `5090-1`, `5070-laptop`, `5060-laptop`. Pin identical RTX sources, isolate compiler caches by device and keep the source snapshot available until the queue finishes.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.interaction_cohort run "$root" 5090-0
python -m benchmarks.index_interactions "$root"
```

The runner waits for GPU and disk headroom before starting each child. Creating `$root/<device>/STOP` pauses at a job boundary. Reusing the same command and matching manifest skips completed archives and preserves incomplete journals. Three consecutive failed workers stop the queue. Inspect the device log and per-job logs before resuming.

Copy each device's `manifest.json` and completed `m*.json.gz` files into the corresponding subdirectory under the aggregate root. [The CPU indexer](../benchmarks/index_interactions.py) checks source, model, device, replay and archive identity. It updates `dataset.sqlite` and `status.json` incrementally. Keep the compressed records for full event traces, profiling, winner evidence and raw probe samples.

| Table or view | Intended use |
|---|---|
| `runs` | Model, device, split, requested effort, policy, environment, replay timing and memory |
| `searches` | Actual session, context, stop reason, confirmed winner and decision record |
| `trials` | Individual proposals, features, outcomes, eligibility and timing |
| `prefixes` | Best eligible latency seen so far and cumulative evaluation time in each session |
| `mutation_examples` | Eligible parent/child measurements within one session |
| `attention` | Paired microsecond measurements by stage, baseline, challenger and pack |
| `contrasts` | Four-arm interaction estimates in milliseconds, arm features and raw observations |

For a valid contrast the additive interaction is `joint_ms - a_ms - b_ms + parent_ms`. Negative values indicate a lower latency than the two separate changes predict. Filter noisy or inconsistent comparisons before learning a heuristic. Parent/child ratios alone cannot attribute an improvement to interaction. Compare attention candidates only against their own stage baseline. Projection screens measure isolated projections. Prefix scores exclude confirmation and setup and are optimistic estimates of the best observed trial.

Use `runs.fold` to keep budgets and devices for a common architecture together. The split has 85 training, 8 validation and 7 held-out model descriptions. For single-operator learning, also hold out repeated operator geometries across models. Keep confirmation, future outcomes, winner IDs and measured timings out of input features. Failures and unstable trials can inform feasibility. Use eligible measurements for latency regression.

```sql
SELECT device, effort, count(*) AS runs, count(DISTINCT model) AS models
FROM runs GROUP BY device, effort;

SELECT family, mutation, count(*) AS probes, avg(interaction_ms) AS interaction_ms
FROM contrasts JOIN runs USING(run)
WHERE valid AND fold = 'train' GROUP BY family, mutation;
```
