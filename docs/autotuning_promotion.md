# First-hit qualification of the learned opening

**Follow-up.** The [integrated 5090 reprofile](autotuning_integrated.md)
covers the production candidate order, the faster dense seed and the
assignment guard. This earlier study used a benchmark-only installer.
Its rejected result remains below for comparison.

## Question and scope

Does the [frozen opening](autotuning_quality.md) help after early stopping,
paired winner confirmation, persistent caching, compilation and graph replay?
The target is the **training forward and backward of one complete feed-forward
layer**. Dense cases measure MXFP8 SwiGLU including both projections. Sparse
cases measure router affinity, Sinkhorn, quotas, repair, metadata, expert work,
combine and all gradients in one graph. Each MoE uses one flat routing pool
and no shared expert.

The comparison holds numerical policy fixed. It covers two RTX 5090s,
Torch 2.15.0+cu132, Triton 3.9.0 and CuTe DSL 4.9.0. It excludes attention,
optimizer steps, distributed communication and training convergence. The trials
use synthetic weights and activations. These results do not qualify a different
GPU, packed per-sequence routing, NVFP4 forward, inference, BF16 weight gradients
or different search presets.

## Results on the 12 held-out layers

**Nine validated wins, two identical selections and one rejected speedup.**
There were no confirmed slowdowns. The median measured speedup across all 12
was 1.043×. The geometric mean on the 11 numerically valid comparisons was
1.105×. The 1.097× on ID 10 is diagnostic. Its forward transport changed hard
assignments. Neither the balanced nor the thorough result on that row qualifies.

| Layer | Valid wins | Same | Rejected | Geometric mean on valid cases |
|---|---:|---:|---:|---:|
| Dense | 4 | 2 | 0 | 1.031× |
| MoE | 5 | 0 | 1 | 1.200× |

The times below include forward and backward, in milliseconds. The first two
timing columns are balanced. Deep uses the learned opening with thorough effort.
Error is the largest relative L2 discrepancy for the learned balanced schedule
across every tensor and input. Dense labels give hidden width. MoE labels give
expert count, expert width and number of routed experts.

| ID | Layer | Tokens × width | Current | Learned | Deep | Speedup | Regret | Error | Decision |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | Recompute 7424 | 18,432 × 2048 | 17.248 | 17.257 | 16.804 | 1.000× | 2.72% | 0.000% | Same |
| 1 | MoE 32×128 top-2 | 10,752 × 512 | 1.280 | 0.750 | 0.748 | 1.707× | 0.20% | 0.174% | Win |
| 2 | MoE 96×128 top-4 | 7,680 × 1536 | 2.279 | 2.181 | 2.196 | 1.045× | 0.00% | 0.317% | Win |
| 3 | Saved 6784 | 4,608 × 2048 | 3.609 | 3.285 | 3.276 | 1.099× | 0.24% | 0.006% | Win |
| 4 | Saved 2944 | 7,680 × 1024 | 1.384 | 1.354 | 1.334 | 1.022× | 1.49% | 0.004% | Win |
| 5 | MoE 32×384 top-8 | 6,144 × 2048 | 4.567 | 3.926 | 3.898 | 1.164× | 0.64% | 0.004% | Win |
| 6 | MoE 32×128 top-2 | 7,680 × 2048 | 1.707 | 1.647 | 1.645 | 1.037× | 0.18% | 0.155% | Win |
| 7 | Recompute 4352 | 7,680 × 2048 | 4.042 | 3.930 | 3.931 | 1.028× | 0.06% | 0.005% | Win |
| 8 | Recompute 6016 | 12,288 × 2048 | 9.158 | 9.159 | 8.999 | 1.000× | 1.86% | 0.000% | Same |
| 9 | MoE 60×256 top-6 | 7,680 × 512 | 1.344 | 1.163 | 1.146 | 1.156× | 1.40% | 0.008% | Win |
| 10 | MoE 32×384 top-4 | 13,824 × 2048 | 6.734 | 6.141 | 6.113 | 1.097× | 0.51% | 3.364% | Rejected |
| 11 | Saved 3840 | 13,824 × 1024 | 2.995 | 2.873 | 2.879 | 1.041× | 0.00% | 0.011% | Win |

Across all 12 timing rows the median / P90 / maximum regret fell from
4.29% / 17.23% / 71.07% to 0.38% / 1.86% / 2.72%. This clears the proposed
1% / 3% / 7% sample targets, even with the two wide MLP ties. P99 equals the
maximum at this sample size and says little about rare failures. ID 0 missed
the separate 98% throughput check against the longer search in all four blocks.
The two balanced policies installed identical schedules there.

The warm incremental allocation difference across the panel ranged from
−3.0 to +2.27 MiB. ID 1 would recover the observed first-hit premium in
approximately 979 layer calls. For ID 6 the same estimate was about 58,621
calls. It depends on the number of layers sharing a cached shape, the run
length and the one-off cost of compilation.

## Follow-up checks

**ID 10, hard routing.** Across four batches per sparse case, the learned
policy changed five of 215,040 token assignments. All five occurred in the
first batch of ID 10. The largest relative L2 difference there was 3.364%
in the up-projection weight gradient of expert 7. The routing affinity
layout stayed the same in both balanced arms on all six MoEs.

The [transport diagnostic](../benchmarks/quality_transport.py) held the
saved weights, affinity layout and inputs fixed, explicitly bound the
selected router configurations, and checked 16 batches on ID 10. It used
the existing transformer preflight helper to copy the incumbent forward
geometry, row backend and column shard count. In this case the forward
reduction switched back from 64 to 32 shards, and column groups from two
to one. The learned backward, quota and metadata schedules stayed in place.

| Schedule | ms | Speedup | Changed assignments | Worst relative L2 |
|---|---:|---:|---:|---:|
| Current | 6.723 | 1.000× | 0 | 0% |
| Learned | 6.135 | 1.096× | 5 | 4.523% |
| Learned with incumbent forward reduction | 6.146 | 1.094× | 0 | 0.127% |
| Learned experts with complete incumbent router | 6.732 | 0.999× | 0 | 0.014% |

The preserved reduction passed on all 221,184 token rows, including the
original failing batch. This isolates an effective repair on that case. It
does not certify a dynamically selected fallback across the full panel.
The original rejection remains in the results. No modified winner was
written to disk.

**ID 4, timing variability.** This was the only comparison with more than
2% relative spread between the fastest and slowest paired speedup. An
independent reload of the same schedules reproduced 1.023× versus 1.022×
originally. Both runs showed a consistent direction and an order effect.
The four ratios on repeat were 1.041, 1.006, 1.006 and 1.039. Treat the size
of this small gain cautiously. The primary table uses the original run.

## First-hit costs and selection

The 36 cold runs wrote 72 winners. All completed two confirmation rounds.
There were 1,022 successful trial evaluations, of which 435 were screening
observations and 587 were eligible latency measurements. No screen was promoted.
Balanced current took 403.09 s summed over the 12 FFNs. Balanced learned took
412.88 s (+2.43%), measuring 230 trials versus 221. Opening construction
accounted for 1.71 s in aggregate. Hardware overlap and the cost of different
compiled schedules also affect first-hit time.

| Median first forward + backward | Current balanced | Learned balanced | Learned thorough |
|---|---:|---:|---:|
| Dense | 26.06 s | 26.15 s | 42.78 s |
| MoE | 39.08 s | 40.18 s | 78.00 s |

Three of six learned expert winners came from retrieved schedules and three
from grouped mutations. Two routing winners were retrieved, two were ordinary
coverage probes, one was a transferred pair and one a grouped mutation. The
dense winners split evenly between ordinary structural controls, gate weight
gradient choices and grouped mutations. These counts identify how each
winner was proposed. They cannot attribute a causal gain to an individual
ranking feature or scheduling field.

**The widest recompute MLPs exhaust the budget before the learned choices.**
On IDs 0 and 8 the initial candidate took 81.64 and 42.46 ms per measured step.
The next structural control took 17.28 and 9.31 ms. The first evaluations
alone took 13.5 and 8.8 seconds including compilation. The admission estimate
then reserved time for confirmation. Both policies selected the same control
in two trials. With thorough effort, gate dW proposals won at attempts 11
and 5. A useful follow-up is to measure the cost of evaluating the fast
structural control first, keeping independent incumbent confirmation intact.

## Experimental design

- [Workload selection](../benchmarks/quality_promotion.py) uses seed 83471,
  the existing architecture hash split, and six dense and six sparse cases.
  Three dense cases save MXFP8 state and three recompute. The exclusion list
  contains the historical architectures, the fitting inputs, the previous
  acquisition plan including its test panel, and shapes with positive mutation
  evidence. It excludes coincident physical component dimensions even across
  saved-state modes. The generator filters unsupported attention head counts
  before constructing the layer fixture. Only the FFN enters the measurement.
- Each board ran three dense and three sparse cases. The current balanced search
  ran first on three cases per board and the learned balanced search first on
  the other three. The final reference was an independent thorough search with
  the learned opening. The model, donor bank and mutation rules stayed frozen.
  Each arm used its own interpreter, runtime winners, journals, CUDA, CuTe,
  Triton and Inductor caches.
- Each search uses the public first forward and backward with
  `autotune="balanced"`, progressive effort, MXFP8 weight gradients,
  two finalist rounds and automatic compile-ahead workers with depth five
  and speculative export. The benchmark intercepts only the construction of
  the MLP, expert and flat routing tuners to install proposals. The affinity
  tuner runs its usual two-point comparison. The public runtime still controls
  early admission, numerical checks, timing eligibility, qualification against
  the dense incumbent and winner writes.
- Balanced permits 16 trials and 30 seconds per component. Thorough permits
  32 and 90. These limits are soft. Cold time starts after construction and
  device synchronization. It includes the first FFN forward and backward,
  search, confirmation and compile-pool teardown. It excludes interpreter
  startup and fixture initialization. Single cold samples are sensitive to
  CPU contention. Projected break-even calls use additional cold seconds
  divided by the warm time saved per layer invocation.
- A [fresh verification process](../benchmarks/quality_deployment.py) rejects
  missing winners, mismatched IDs, changed model parameters or inputs, and
  attempted winner writes during reload. The arms load sequentially into that
  process and can share compiler work. Reload durations are diagnostic only.
  All three graphs compile with Inductor fullgraph and static shapes. A single
  outer CUDA graph per arm captures training forward, input gradients and all
  trainable parameter gradients. The MoE graph exposes the actual expert IDs
  from the router invocation feeding the experts, avoiding a second routing pass.
- Validation uses the original inputs and three fresh input and upstream
  gradient pairs. Each output and gradient must have relative L2 error at most
  1% against the current balanced schedule on each batch. One changed batch
  also compares graph replay with uncaptured execution of the compiled function.
  Expert assignment sets must match exactly. The comparisons are against the
  current policy at the same arithmetic precision.
- Timing uses the final changed batch and all three graphs. Any two graphs
  follow ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between
  blocks. Each sample averages the same number of CUDA graph replays within a
  case. Speedup is the median of four within-block current / learned latency
  ratios. A win needs at least 1.015× and the same direction in every block.
  Equal cached schedules count as identical. Regret compares median normalized
  latency with the best of the three deployed schedules. The reference can
  miss faster legal configurations. The [regression benchmark](tuning_regression.md)
  also checks whether balanced sustains at least 98% of the best throughput.
  A consistent miss means one competitor beats that threshold in all four
  directly paired blocks.
- The [auditor](../benchmarks/quality_release.py) checks journal counts, timing
  eligibility, exact winner identity, consistency of GPU and software versions,
  replay order, samples and tensor checks. The [raw report](autotuning_promotion.json)
  includes the complete panel, asset digests, wall times, winning strategies,
  memory deltas, replay samples, device observations and per-tensor errors.

## Reproduction

In an RTX development environment, unpack the frozen artifact into a new private
directory and reconstruct the workload list from the report.

```bash
export STUDY=/tmp/rtx-first-hit-$(date +%s)
python -m benchmarks.quality_report unpack "$STUDY" autotune_priors/quality_opening_v1.json.gz
python -m benchmarks.quality_release "$STUDY" docs/autotuning_promotion.json --restore-panel
```

Run this from the repository root on two idle RTX 5090s. Each shard processes
one layer at a time. The supervising process launches a fresh interpreter per arm.

```bash
python - <<'PY'
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys

root = pathlib.Path(os.environ["STUDY"])
cases = json.loads((root / "panel.json").read_text())

def run_shard(board):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(board))
    for c in cases:
        if c["board"] != board:
            continue
        for arm in [*c["order"], "replay"]:
            subprocess.run(
                [sys.executable, "-m", "benchmarks.quality_promotion",
                 str(root), str(c["index"]), arm], env=env, check=True,
            )

with concurrent.futures.ThreadPoolExecutor(2) as pool:
    list(pool.map(run_shard, [0, 1]))
PY
python -m benchmarks.quality_release "$STUDY" "$STUDY/summary.json"
```

For the targeted diagnostic, run
`CUDA_VISIBLE_DEVICES=0 python -m benchmarks.quality_transport "$STUDY" 10`
on the same board used for ID 10. To repeat a timing check, create a new
`repeat-0` or `repeat-1` directory under the study, copy the panel manifest
there and link that case's three cold directories into it. Run the replay
command against this new root. Re-run the collector to include both the
original evidence and any diagnostics.
