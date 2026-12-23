# Cost-aware search and the second tuning dataset

December 23, 2026. This is a benchmark experiment. The default tuner and its persistent winners stay independent of the learned policy.

## What changed

1. [Verified proposals](../benchmarks/search_rules.py) come from mirrored reverse ablations that passed the 1.5% gate on two or more seeds. The library has 60 routing and four expert rules. Eight have supporting evidence on multiple workloads. A proposal requires a compatible SM120 training workload within a factor of four on every selected dimension, matching old field values, a legal result, and an exact serialization round trip. Transitions across boards require explicit opt-in and carry a transfer flag. A rule can propose a candidate. Only evaluation and confirmation can promote it.
2. [Cost estimation](../benchmarks/search_cost.py) reconstructs the export jobs for each recorded configuration, tracks reuse across a session and fits log elapsed time. The historical label includes preparation, evaluation and other trial overhead. One factory request can produce several compiled objects. The second dataset records submit, start and end times per job, worker build counts, outstanding requests and the wait observed by the evaluator. Worker startup is included.
3. [Candidate selection](../benchmarks/search_acquisition.py) preserves the initial controls, coverage order, bandit and correctness gates. Within each adaptive strategy it scores legal proposals by expected positive improvement per predicted second. Utility training assigns zero to ineligible trials. The policy adds a parent-conditioned success estimate and discounts the exploration bonus by routing reliability. Exploration widths and the queue correction are heuristics. Grouped opportunities deliberately sample verified rules and dense tile, stage, register and schedule alternatives. The policy can stop when no scored option fits after eight observations or on a sustained low-gain plateau after twelve. Ordinary opening admission can finish the search before any adaptive decision.
4. [Collection](../benchmarks/acquisition_cohort.py) reserves 12 architectures and schedules 48 new training architectures, evenly split between dense and sparse, with a shared expert on half the sparse models. These are component searches with seeded synthetic operands. The manifest excludes all earlier architecture keys and excludes matching component workloads from the reserved set. Check the original session workloads again before final evaluation if the earlier data changes.

## Measured evidence

Historical training used 9,971 trials. The table compares mean absolute trial-time error on the architecture validation split against a training-set median per family.

| Family | Validation trials | Median baseline | Learned estimate |
|---|---:|---:|---:|
| Expert | 307 | 1.274 s | 0.399 s |
| Routing | 324 | 1.231 s | 0.570 s |
| Dense and shared MLP | 179 | 0.724 s | 0.376 s |

Two RTX 5090 pilots revisited known cases from the previous panel. Each arm had a 50-second budget, 16-trial cap and six export workers. The replay ratio is current kernel time divided by challenger kernel time. Each replay used ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between blocks. Promotion evidence requires a median gain of at least 1.5% and agreement across all four blocks.

| Component | Trials, current → guided | Distinct jobs | Search wall | Selected kernel replay |
|---|---:|---:|---:|---:|
| M15 experts | 16 → 16 | 64 → 50 | 18.02 → 18.57 s | 1.007×, inconclusive |
| M23 flat routing | 11 → 13 | 47 → 52 | 40.34 → 46.74 s | 3.546× |

In M23 the winning proposal changed QB threads from 128 to 256 and enabled quota early exit on its parent. The two final configurations also differ on other fields. The ratio compares complete selected schedules. It cannot establish the marginal effect of either edit or a general model speedup. [Trial details, configurations and replay blocks](search_acquisition_pilots.json).

## Operation and interpretation

The second dataset schedules 40 searches per 5090 and 22 per laptop. Its 124 searches include 16 paired controls, 90 ordinary guided runs and 18 deeper guided runs. The ordinary limit is 16 trials in 60 seconds, the deeper limit is 32 in 100 seconds. Four smaller models are repeated across all boards. The workers use six compiler processes on desktops and four on laptops.

The collection launched under `autotune_logs/acquisition-1223-b`. The plan, policy artifacts, source snapshot and atomic per-run archives live there. `status.json` tracks indexed runs. The local collector retrieves completed laptop archives and queue logs every 30 seconds. Queue workers check for other GPU processes between tasks. A file named `STOP` in the worker's local root or board directory stops admission after the current task. Restarting the same queue skips completed archives.

To create a new collection, use the first [dataset and training pipeline](search_learning.md) to produce the session archive, rank and mutation models. The following commands use an empty output directory and the verified ablation summary. Set CUDA_VISIBLE_DEVICES to a single idle GPU UUID for the queue.

```bash
python -m benchmarks.search_learning reliability "$learn"
mkdir -p "$out"
cp "$learn"/{rank,mutation,reliability}_model.json "$out/"
python -m benchmarks.search_rules "$reverse/summary.json" "$out/rules.json"
python -m benchmarks.search_cost "$learn" "$out"
python -m benchmarks.acquisition_cohort prepare "$out"
python -m benchmarks.acquisition_cohort queue "$out" "$board"
```

For a standalone pilot, generate the earlier panel cases and place the chosen case and all four models plus rules in a fresh directory. Run `benchmarks.search_holdout` once per arm with `--model 23 --seconds 50 --trace`, first using `current`, then `acquisition`, then `promoted --challenger acquisition`. Each run needs a fresh process.

```bash
python -m benchmarks.acquisition_cohort status "$out"
python -m benchmarks.acquisition_index "$out"
python -m benchmarks.acquisition_report "$out"
```

The [index](../benchmarks/acquisition_index.py) stores trials, export jobs and proposals separately in `acquisition.sqlite`. The [report](../benchmarks/acquisition_report.py) writes `diagnostics.json`. It joins decisions to observations by trial number and configuration ID. Unevaluated options have no performance labels. Rule wins are single observed improvements over eligible parents. Search-time ratios are screening signals subject to selection bias. Verify shortlisted comparisons with independent interleaved replays. Recalibrate queue wait and setup separately before testing a frozen policy on the 12 reserved models.
