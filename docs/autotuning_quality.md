# Equal-time autotuning quality on unseen shapes

This benchmark tests how much GPU time a user gives up by stopping search early.
This study changed the opening of a training search in the benchmark. See the
[later production qualification](autotuning_integrated.md) for the deployed scope.

The [first-hit follow-up](autotuning_promotion.md) measures the schedules the
public layers actually save and reload under normal early stopping.

## Results on two RTX 5090s

The experimental search won **11 of 12** component comparisons, with one
inconclusive result and no confirmed losses. All 768 search attempts completed,
and all 608 replay observations passed timing eligibility. At the fixed cutoffs,
the current policy had 102 eligible results in 203 attempts. The experimental
policy had 109 in 179. Median speedup was **1.050×** across components. Two large
routing gains pull the geometric mean up to 1.265×, or 1.079× excluding routing.
These are isolated forward and backward component timings. An end-to-end training
speedup would depend on the frequency and cost of each component.

| Component | Cases | Confirmed wins | Median speedup | Median regret | Worst regret |
|---|---:|---:|---:|---:|---:|
| MXFP8 dense MLP | 6 | 5 | 1.027× | 0.61% | 4.25% |
| MXFP8 balanced experts | 3 | 3 | 1.193× | 0.12% | 0.62% |
| Balanced routing | 3 | 3 | 2.420× | 1.46% | 15.02% |

| Search | Median regret | P90 | P99 / max |
|---|---:|---:|---:|
| Current at cutoff | 6.79% | 178.31% | 233.34% |
| Experimental at cutoff | 0.37% | 4.25% | 15.02% |
| Current after 32 trials | 4.94% | 106.66% | 118.02% |
| Experimental after 32 trials | 0.00% | 0.43% | 4.25% |

Only the median met the 1% / 3% / 7% targets at the fixed cutoffs. With twelve
cases, P90 is the second-largest observation and P99 is the maximum. All three
sample thresholds were met at 32 attempts, which used different elapsed times.
Keep the opening experimental until a new panel tests the following two misses.

- **57, routing** with 12,288 tokens, 32 experts and top-4. The deadline selection
  improved by 2.420× but left 15.02% on the table. A grouped mutation at 28.21 s
  changed only the metadata backend and thread count from Torch / 128 to CuTe / 256.
  Try that joint choice on promising parents earlier in search.
- **48, recompute MLP** with 9,216 tokens, width 1,536 and hidden width 4,608.
  The current search found a faster random schedule at 23.11 s. It jointly changed
  down dX, gate dW and the recompute pipeline. The 4.25% residual gap persisted at
  32 experimental attempts. Test complete multi-role schedules on wide MLPs.

### Independent replay by architecture

Times are medians of block medians in milliseconds. Speedups use paired ratios.
The final column identifies how the experimental deadline candidate was proposed.
For example, ID 49 used a verified transition from eight to four quota cache items
and 128 to 256 quota threads. Its 3.285× gain covers the entire selected schedule.

| ID | Component | Current ms | Experimental ms | Speedup | Experimental regret | Proposal |
|---:|---|---:|---:|---:|---:|---|
| 48 | MLP | 4.2639 | 4.1629 | 1.025× | 4.25% | Gate dW |
| 49 | Routing | 0.8649 | 0.2632 | 3.285× | 1.46% | Coupled edit |
| 50 | MLP | 0.7691 | 0.7533 | 1.021× | 0.00% | Grouped mutation |
| 51 | Experts | 1.0667 | 0.8737 | 1.220× | 0.12% | Local search |
| 52 | MLP | 0.6984 | 0.6789 | 1.029× | 0.00% | Grouped mutation |
| 53 | Routing | 0.2681 | 0.2511 | 1.067× | 0.00% | Retrieved schedule |
| 54 | MLP | 6.2963 | 6.0927 | 1.034× | 2.11% | Gate dW |
| 55 | Experts | 4.5332 | 3.8001 | 1.193× | 0.00% | Retrieved schedule |
| 56 | MLP | 0.3514 | 0.3485 | 1.009× | 0.00% | Down dW |
| 57 | Routing | 0.9727 | 0.4019 | 2.420× | 15.02% | Coupled edit |
| 58 | MLP | 0.3432 | 0.3337 | 1.029× | 1.22% | Gate dW |
| 59 | Experts | 0.6161 | 0.5221 | 1.180× | 0.62% | Retrieved schedule |

## Historical gaps

[Prefix analysis](../benchmarks/quality_regret.py) keeps the longest session for each
model, board, family and saved-state mode. At prefix length N, a session needs at least
2N attempts. Failures and short screens consume attempts. Only successful, eligible
full measurements enter the ratio. Regret is 100 × (best prefix time / best full-session
time − 1). Lower is better. Percentiles use the median and nearest ranks for P90 and P99.

| First N attempts | Cases | Median | P90 | P99 |
|---:|---:|---:|---:|---:|
| 8 | 188 | 2.62% | 38.39% | 216.89% |
| 16 | 161 | 0.68% | 8.03% | 123.47% |
| 32 | 61 | 0.66% | 3.60% | 10.58% |

At 16 trials the median / P90 gaps were below 0.01% / 3.94% for dense MLPs,
0.82% / 3.56% for experts and 5.30% / 103.32% for routing. The set of cases
changes with N. These comparisons use the original observations and are subject
to noise from selecting the minimum. The prospective study below replays finalists
independently.

## What changed

1. [Training](../benchmarks/quality_train.py) uses 117 training architectures and
   12,697 trials. Three gradient-boosted regressors predict within-session utility
   (best time / trial time)⁸. The 741 failed or ineligible examples score zero.
   The 5,865 dense, 3,476 expert and 3,356 routing observations also supply up to
   one schedule per shape, saved state and SM count from the deepest eligible history.
2. A separate classifier predicts a gain of at least 1.5% over the parent.
   It sees 5,029 transitions with 345 positives. Inputs include workload, SM count,
   memory, parent fields, edits and numeric deltas. Ranking also uses estimates of
   reduction work and tile waves. No holdout timings are features.
3. [Opening selection](../benchmarks/quality_search.py) keeps the initial configuration
   and protects two ordinary dense proposals or three sparse proposals. It considers
   up to eight nearby usable schedules, rejects illegal candidates and deduplicates
   canonical configuration IDs. It scores candidates within roles by utility plus
   0.2 × predicted mutation probability, with a proximity bonus for retrieved schedules
   and a 0.08 penalty per already selected matching execution path. It fills up to
   ten opening slots, then leaves the ordinary adaptive search in charge.
4. Dense proposals cover the forward, input-gradient and weight-gradient choices
   of both projections. Sparse proposals transfer 60 routing and four expert rules
   covering two or three joint edits. The planner also combines disjoint compatible
   rules. Every changed field must survive serialization exactly. A transferred
   schedule must earn fresh evidence. Routing also explores backward-only sharding
   and coupled row/column changes.
5. Across the 12 openings, the planner saw 1,298 proposals, rejected 294 illegal
   choices and 222 duplicates, and scored 782. Planning took 1.74 seconds in total.
   A second CPU fit reproduced the serialized model and both summaries byte for byte.

The protected proposals matter. On historical validation pools, unconstrained
reranking of the first four choices improved median regret from 5.01% to 1.65%
for dense, 4.25% to 0.25% for experts and 4.97% to 3.20% for routing. The worst
routing miss grew from 32.22% to 420.83%. These small retrospective pools had
three, seven and seven cases respectively.

## Prospective protocol

The [panel](../benchmarks/quality_panel.py) assigns one training component per
reserved architecture. All 12 architectures and their component geometries are
absent from the historical and fitting inputs. The source rules have no positive
evidence on any reserved geometry. This is a joint test of the policy. It cannot
isolate the benefit of the learned model from better candidate generation.

Each pair used the same RTX 5090, seed 19381, Torch 2.15.0+cu132, CuTe DSL 4.9.0,
Triton 3.9.0, Inductor evaluator, basic speculative preview, automatic worker count
(12 here) and queue depth five. Each of two boards ran three cases with the current
arm first and three with the experimental arm first. Searches used fresh processes
and private CUDA, Inductor, Triton and CuTe object caches.

Both policies continued for 32 trials under a 90-second safety limit with adaptive
early stopping disabled. The comparison uses the fastest eligible result recorded
within 16 seconds for dense, 18 for experts and 25 for routing. The clock starts
after fixture construction and synchronization. It includes search construction,
ranking, compilation and measurement through the recorded observation. Later
confirmation and teardown are outside the cutoff. This measures what the search
has found by the deadline, independently of the final cache admission decision.

[Replay](../benchmarks/quality_replay.py) recompiles and validates each unique
selection from the two deadlines and two full 32-trial searches in a fresh process.
Each pair sees ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between
blocks. The speedup is the median of block ratios of current to experimental
median latency. A win requires at least 1.015× and agreement in all four blocks.
A single ineligible replay invalidates that case. For regret, divide each finalist's
block median by the current deadline finalist's block median, take the median
across blocks, then compare to the best normalized finalist. The reference is
limited to those finalists. It does not establish a global optimum.

## Reproduction

The [frozen research bundle](../autotune_priors/quality_opening_v1.json.gz)
contains the split, rules, model, training audit and historical regret. It is
disabled for deployment. In an RTX development environment use a new directory
on a free board. Run each arm in its own interpreter.

```bash
study=/tmp/rtx-quality-$(date +%s)
python -m benchmarks.quality_report unpack "$study" autotune_priors/quality_opening_v1.json.gz
export CUDA_VISIBLE_DEVICES=0
for arm in current quality compare; do
    python -m benchmarks.quality_panel "$study" 48 "$arm"
done
```

For the full panel, run that loop once per model ID 48 through 59, reversing
the first two arms on IDs 54, 55, 56, 57, 52 and 58. Keep both searches and
the replay on the same board. After all 12 pairs finish, run
`python -m benchmarks.quality_report collect "$study" "$study/report.json"`.
The [recorded report](autotuning_quality.json) includes the environment, proposal
plans, finalist configurations and per-block measurements.
