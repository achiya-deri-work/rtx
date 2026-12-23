# What the autotuner learns from cold searches

## Follow-up · December 23

The default progressive MLP search now tries two specific schedules earlier. Flat routing uses queued graph samples and bounded retries. Learned ranking remains benchmark-only. The sections below this follow-up describe the original screening study. [Matched measurements](search_learning/followup.json) include opening IDs, validation errors, replay groups, cold searches, ranker scores and timing acceptance.

### Saved activations and shared experts

On SM120, a training SwiGLU with saved MXFP8 state, equal input and output width, at least 1,024 tokens and hidden width at least twice the input now tries an existing legal ping-pong schedule first after the mandatory initial configuration. This was trial four in the archived searches.

For small recomputed bottlenecks, the first two challengers are the eight-way dW split and a variant combining backward overlap, staged scale recycling and a scale load vector of two. This targets narrow shared experts by geometry. It also applies to equivalent standalone MLPs. The filter requires SM120 with at least 128 SMs, at least 3,072 tokens, equal input and output width, hidden width between 128 and half the input and input × hidden at most 131,072. The variant replaces a lower-priority opening slot. The legality checks, trial cap, precision, saved state and existing measured winners are preserved.

| MLP model | Tokens × width × hidden | Control ms | Challenger ms | Speedup |
|---|---|---:|---:|---:|
| Saved 20 | 3072 × 512 × 1024 | 0.1723 | 0.1440 | 1.197× |
| Saved 8 | 4096 × 1536 × 6144 | 2.6346 | 2.3167 | 1.139× |
| Saved 32 | 12288 × 256 × 512 | 0.2125 | 0.1615 | 1.316× |
| Shared 39 | 6144 × 768 × 128 | 0.1115 | 0.1008 | 1.106× |
| Shared 1 | 4096 × 512 × 256 | 0.0877 | 0.0809 | 1.082× |
| Shared 43 | 16384 × 256 × 128 | 0.1390 | 0.1119 | 1.242× |
| Shared 21 | 3072 × 1024 × 128 | 0.0799 | 0.0734 | 1.087× |

The controls are the old first challenger for saved MLPs and the unmodified eight-way split for shared experts. Latencies are pooled medians. Speedups use the four-group estimator described in P3. Every group favored the challenger on these selected 5090 workloads. A larger search could already find some of these schedules. These comparisons do not establish a whole-model gain or a gain against the previous fully tuned winner.

A fresh 30-second Balanced search on model 20 promoted the new trial two and finished in 20.02 seconds. Model 39 promoted the new trial three out of five and finished in 23.01 seconds. The replay harness verified identical opening IDs at Quick, Balanced and Thorough effort. The resume tests also check that expanding the budget does not repeat a measured candidate.

### Experts at matched counts

Both arms completed all 16 trials under a 60-second ceiling with early admission disabled. Both kept confirmation, legality and timing gates. The 5090 used the same seed and alternating first arm as the original study for each workload.

| Expert model | Current → learned search time | Fastest observed replay | Actual promotion replay |
|---|---:|---:|---:|
| 63 · 8 experts, top 4 | 16.29 → 17.68 s | 1.036× | 1.036× |
| 15 · 32 experts, top 6 | 17.76 → 19.95 s | 1.007× | 1.005× |

For model 63, matching trial counts reduced the previous 1.092× advantage to 1.036×. Both search order and early stopping matter. Model 15 stayed below the 1.5% threshold. The learned arm picked a different finalist after confirmation, so both comparisons were replayed independently.

### Flat routing

The previous evaluator synchronized after every sample. It now queues the sample series and uses the shared graph timer with a 3 ms minimum batch and at most two retries at 12 and 48 ms. Each series keeps its requested sample count. The normal stationarity threshold applies to each attempt. Rejected series stay in the metadata. Latencies use a single fixture as the unit. The new measurement contract invalidates the old flat routing winner key, so the first lookup can retune.

Each GPU tested four schedules from one workload, 16 series per method per schedule, with the same graph in both arms. The times below cover the sampling procedure including retries, excluding compilation, warmup and gaps.

| Board and model | Eligible old → new | Mean sampling cost old → new | Series requiring retries |
|---|---:|---:|---:|
| 5060 Laptop · 87 | 35 → 58 of 64 | 84.77 → 186.86 ms | 26 |
| 5070 Laptop · 71 | 55 → 64 of 64 | 23.89 → 34.23 ms | 5 |
| 5090 · 79 | 64 → 64 of 64 | 32.95 → 32.99 ms | 0 |

All six remaining rejected series on the 5060 were the wide warp quota backend. This trades extra calibration time for more usable evidence on unstable devices. The laptop study applied both timers to existing validated captures from the cohort snapshot. The 5090 also exercised the updated runtime end to end.

The benchmark now trains a second classifier on all 2,792 historical routing training trials to predict timing eligibility. It can preserve the first two geometric controls if any of the first three predicted probabilities falls below 0.90. Accounting for the mandatory initial candidate alone removes the original offline all-invalid shortlist on validation. With the guard, 18/21 comparable validation searches reached 1% in three trials versus 17/21 with the initial candidate alone. One further validation session lacked any usable trial. Both policies hit 9/12 on test and the guard reduced mean test utility from 0.953 to 0.930. The threshold was explored on the existing data, so these are exploratory results. The labels also predate the timer change.

On fresh 5090 searches the guard preserved no extra slots on either shape. Model 79 selected the same schedule. Model 23 replayed at 1.011×, below the acceptance threshold. The 30-second observation cutoff was enforced even when a final evaluation or shutdown ran over. Total wall time reached 32.51 s on model 79's current arm. Keep the learned routing guard experimental and collect new timing labels before fitting it again.

### Repeat the follow-up

After the profile, mutations, rank and cases stages below, use a fresh directory per comparison with the same case and model JSON files. Keep a pair on one idle board and set `CUDA_VISIBLE_DEVICES` to that board's UUID.

- Run `python -m benchmarks.search_openings "$out" --model 39` for a matched replay. Select 20, 8, 32, 39, 1, 43 or 21. Add `--cold` for an independent 30-second Balanced search.
- For expert searches add `--fixed-trials 16 --seconds 60` to the current and learned arms of `benchmarks.search_holdout` for models 63 and 15. Use `compare` for fastest observations and `promoted` for final selections.
- Run `python -m benchmarks.search_learning reliability "$out"` and add `--route-guard` to the learned routing arm for models 23 and 79. The classifier uses the original training fold.
- Run `python -m benchmarks.routing_timing "$out" --prepare` and then `python -m benchmarks.routing_timing "$out/timing79.json"`. Substitute 71 or 87 for the laptop cases.

## Original screening study

Keep the current production search. The most promising use of the learned order is to bring the best saved-activation MLP candidate forward. One expert search found a faster schedule, but also spent considerably longer searching. Routing needs a safeguard against shortlists with no reliable timing.

## P0 · Time to a good schedule

The [session table](search_learning/sessions.csv) covers all 826 component searches in the [cohort](interaction_cohort.md) trial index. The 345 journals span 90 models on two 5090s and 5060 and 5070 laptops. The ten fused models have no component trials in this index. The separate 5,718 attention panel measurements lack per-candidate completion timestamps and use a different search. They are outside this study.

Of 11,714 trials, 10,912 had eligible timing, 788 had unreliable timing and 14 failed correctness. Of the 49 sessions with no eligible timing, 34 were affinity, 12 routing and 3 experts. They remain in the CSV with empty time-to-target fields.

Medians below use Thorough sessions with eligible timings. The clock runs from the session start to each completed observation and includes compilation, unsuccessful trials and orchestration. Each target uses the lowest eligible median latency observed in that session. The promoted column gives the first sighting of the eventual tuner selection. Confirmation and safety margins can change the choice. In 209 of 777 searches across all efforts the promoted ID differed from the fastest single measurement.

| Component | Usable / total | Within 1%, trial | Within 1%, s | Fastest seen, s | Promoted seen, s | Full search, s | Within 1% by 30 s | Setup share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Router affinity | 46/56 | 2 | 1.27 | 1.29 | 1.25 | 1.41 | 46/46 | 85% |
| Routing | 56/56 | 18 | 47.15 | 55.22 | 51.26 | 72.36 | 10/56 | 78% |
| Experts | 56/56 | 13 | 25.10 | 35.03 | 34.38 | 46.74 | 37/56 | 65% |
| MLP including shared | 77/77 | 4 | 17.88 | 21.32 | 25.42 | 41.55 | 69/77 | 67% |

Setup share sums evaluator `compile_ms` and divides by total session wall time over usable searches. This field includes setup such as validation and graph capture. Missing values contribute zero. [Breakdowns by effort and board](search_learning/profile.json) include missing counts, p90 and regret. Regret is best eligible latency by time t divided by eventual best latency, minus one. Empty means no eligible trial by t.

## P1 · Parent and mutation model

The existing architecture hash keeps all boards, budgets and pack variants together. Training, validation and live test used 76, 7 and 7 models respectively. The input features are workload geometry, SM count, memory, parent configuration, edited fields and numeric deltas. A positive requires an earlier eligible parent in that session and an eligible child at least 1.015× as fast. Ineligible children count as losses. These labels screen for promising edits. A single recorded win still requires a paired replay.

The classifier trained on 3,959 edits with 190 positives. Validation contained 17 positives among 325 edits from 26 searches. The highest-scored 82 contained 16 wins, giving 19.5% versus 5.2% overall. Brier loss was 0.0279 against 0.0511 for predicting the training rate by family. The [calibration and device breakdown](search_learning/mutations.json) shows how small the validation slices are. Treat probabilities as ordering signals.

## P2 · Schedule ranking

The four family regressors trained on all 10,279 training-fold trials. Eligible trials score best observed latency divided by their latency. The 714 unreliable trials and 8 correctness errors score zero. 7,569 eligible trials slower than their incumbent remain in the data. Both tasks use 72 depth-three boosted trees per model. Training checks JSON predictions against scikit-learn. The benchmark scorer needs only Python.

[Offline validation](search_learning/rank.json) sorts the already measured candidates in each comparable search. This gives the ranker access to candidates that adaptive search might discover late. Only live runs measure search performance.

| Best of first three | Current mean score | Ranked mean score | Current within 1% | Ranked within 1% |
|---|---:|---:|---:|---:|
| Affinity | 1.000 | 1.000 | 19/19 | 19/19 |
| Routing | 0.949 | 0.891 | 14/21 | 17/21 |
| Experts | 0.951 | 0.984 | 12/22 | 16/22 |
| MLP | 0.976 | 0.974 | 6/10 | 6/10 |

The ranked routing shortlist had one all-ineligible top three. This explains much of the lower mean despite more close finishes.

## P3 · Live held-out searches

Each row is one training component from a different test architecture. No exact component workload in this panel occurs in training. Fresh processes use the same seed 19381, input generation, reference checks, isolated kernel caches, Balanced policy, 16-trial ceiling, six compiler workers and depth three. The order of the two policies alternates within each board's queue. The learned search sorts coverage by predicted utility and reranks up to six adaptive proposals per request using utility plus 0.15 times predicted mutation success where a parent exists. The initial candidate and promotion rules stay fixed.

The 30-second budget starts before tuner construction, includes loading and scoring the models, and excludes common fixture construction and process startup. Only eligible observations completed by the deadline count. Every deadline pick also matched the actual promotion. Times below include pool shutdown. Model 23 returned at 29.56 s and finished shutdown at 30.17 s. Scoring alone took 0.7–33.6 ms per learned arm.

| Model and training component | GPU | Trials current → learned | Wall s current → learned | Replayed current / learned latency |
|---|---|---|---|---:|
| 15 · 32 experts, top 6 | 5090-1 | 8 → 8 | 11.29 → 12.64 | Same ID |
| 63 · 8 experts, top 4 | 5090-1 | 8 → 16 | 10.64 → 17.47 | **1.092×** |
| 60 · recompute MLP | 5090-1 | 2 → 2 | 17.36 → 17.90 | Same ID |
| 8 · saved MXFP8 MLP | 5090-1 | 4 → 2 | 25.20 → 22.13 | Same ID |
| 23 · 16-way routing | 5090-1 | 8 → 7 | 29.15 → 30.17 | 1.011× |
| 79 · 64-way routing | 5090-0 | 8 → 8 | 26.16 → 29.87 | Same ID |
| 20 · saved MXFP8 MLP | 5090-0 | 4 → 2 | 23.78 → 20.37 | Same ID |

[Search records and replays](search_learning/holdout.json) include every observation and both timing series for differing picks. The original model 23 run overlapped a queued verification job on GPU 0. The table replaces the entire pair with a clean run on GPU 1. Both runs selected the same IDs. Separate CPU jobs could still affect compiler time.

After warmup the replay order was ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Each group contributes a ratio of medians. All timings must be eligible and all groups must agree on direction with a median ratio of at least 1.015× to count as a win. Routing fell below this threshold. The [reversed expert run](search_learning/reversed.json) reproduced 1.092× and the same trial counts. On the first run the winning learned trial completed at 15.57 s, after the current search had already stopped. These results cannot isolate reordering from the extra exploration it triggered.

Across seven searches, pooled cold time increased from 143.58 to 150.55 s. The two saved MLPs together fell from 48.98 to 42.50 s. These are component search times on synthetic inputs. Neither result estimates whole-model training speed.

## P4 · Dense MLP coverage

[Active schedule analysis](search_learning/dense.json) separates dense activation policies from narrow shared experts. The table counts Thorough searches in which the best later observation beat the best of the first N trials by at least 1.5%. All 77 fastest schedules used prequantization on both forward GEMMs.

| MLP | Searches | After 2 | After 4 | After 8 | Distinct fastest IDs |
|---|---:|---:|---:|---:|---:|
| Dense recompute | 24 | 2 | 2 | 2 | 16 |
| Dense saved MXFP8 | 22 | 22 | 2 | 0 | 12 |
| Shared expert | 31 | 29 | 13 | 12 | 24 |

Balanced stopped at two trials on all 24 recompute searches. On saved activations, 21 of 22 Balanced searches reached trial four while 21 of 22 Quick searches stopped after two. The median opportunity beyond two trials on saved activations was 1.146×. Trial four was fastest in 16 of 22 Thorough sessions. This makes moving a strong saved-state candidate earlier a better target than widening every search.

Within prequantized schedules, all 46 dense Thorough sessions varied gate and down MMA schedules and both weight-gradient split counts. Only one varied the down projection tile height and one varied its stage count. Backward overlap varied on 3/24 recompute and 13/22 saved sessions. These are observed variations among eligible trials. A constant field can reflect constraints, missing proposals or the budget. The figures do not establish that all other settings are legal.

Three deliberately selected late improvements survived a fresh paired replay on GPU 1. A is the fastest eligible schedule among the first four trials and B is the full search's fastest eligible schedule. These probes estimate potential gains on specific cases and do not measure ranker generalization.

| Model | Tokens × width × hidden | Search and winning trial | Replay A / B | Changes in the late schedule |
|---|---|---|---:|---|
| [50 · recompute](search_learning/tail50.json) | 2048 × 512 × 2048 | Thorough 31 | 1.049× | Gate weight gradient from four to two partitions, balanced partition and reduction tile change |
| [24 · saved](search_learning/tail24.json) | 3072 × 512 × 2048 | Extensive 55 | 1.077× | Multiple changes including split reduction, store and load scheduling |
| [39 · shared](search_learning/tail39.json) | 6144 × 768 × 128 | Thorough 26 | 1.111× | Backward overlap, staged scale recycling and a smaller scale vector |

The replay tests the joint configuration. Individual edits need ablations before attributing a gain. Next, test the saved-state opening against a fixed fourth-candidate-first control, give narrow shared experts a dedicated overlap and scale schedule, and compare expert ranking against a current-policy arm forced to explore 16 trials. Keep a reliable routing control in its shortlist.

## Reproduce

Use a fresh output directory and the [cohort index](../benchmarks/index_interactions.py) with its original compressed archives. The training environment used scikit-learn 1.10.0. GPU measurements used Torch 2.15.0+cu132 and CuTe DSL 4.9.0. Run GPU arms individually on an idle board. A pair and its replay must use the same board.

```bash
out=$(mktemp -d)
python -m benchmarks.search_learning profile "$out" --db "$cohort/dataset.sqlite"
python -m benchmarks.search_learning mutations "$out"
python -m benchmarks.search_learning rank "$out"
python -m benchmarks.search_holdout "$out" cases

# Select a single idle GPU by UUID before running the panel.
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
for model in 15 63 60 8 23 79 20; do
    case "$model" in
        63|8|79) order="learned current" ;;
        *) order="current learned" ;;
    esac
    for arm in $order compare; do
        python -m benchmarks.search_holdout "$out" "$arm" --model "$model"
    done
done
python -m benchmarks.search_holdout "$out" report
python -m benchmarks.search_learning dense "$out"
for model in 50 24 39; do
    python -m benchmarks.search_holdout "$out" tail --model "$model"
done
```

The [profiler](../benchmarks/search_learning.py) verifies journal hashes, fold assignment and event ordering. The [trainer](../benchmarks/search_ranker.py) exports the models into the output directory. Only the [benchmark runner](../benchmarks/search_holdout.py) reads them. No runtime policy, cache migration or installation dependency changes are required.
