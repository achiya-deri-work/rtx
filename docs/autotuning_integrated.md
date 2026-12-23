# First-hit FFN ranking on RTX 5090

The integrated opening beat the ordinary search on **12 of 12** compiled
training layers. The median speedup was **1.046×** and the geometric mean
was **1.143×**. The two biggest gains were width-512 MoEs. Excluding those
two brings the geometric mean to 1.057×. One call to each layer would take
56.70 ms with the original winners and 52.99 ms with the new ones, a 1.070×
speedup. These are isolated layer measurements with synthetic inputs.

| Layers | Wins | Median | Geometric mean | Total cold seconds, old → new | Trials, old → new |
|---|---:|---:|---:|---:|---:|
| Dense | 6/6 | 1.029× | 1.041× | 163.7 → 158.2 | 68 → 70 |
| Balanced MoE | 6/6 | 1.125× | 1.255× | 243.2 → 251.2 | 156 → 167 |
| All | 12/12 | 1.046× | 1.143× | 406.9 → 409.3 | 224 → 237 |

## Using the policy

The [runtime selector](../rtx/autotune/_opening.py) runs automatically on
eligible cache misses. A fresh mixed progressive training search needs at
least 16 trials. The following policy reproduces the primary numerical and
confirmation settings when passed as the layer's `tuning_policy`.

```python
policy = rtx.AutotunePolicy.preset(
    "balanced", allow_bf16_dw=False, finalist_rounds=2, seed=83471
)
```

- Eligible hardware is an RTX 5090 with 170 SMs and compute capability 12.0.
  Other GPUs keep their existing search. Quick starts keep their original
  order on budget extension. Existing compatible winners can still be reused.
- The dense path covers MXFP8 SiLU expansion MLPs with equal input and output
  widths, division arithmetic and recomputed or MXFP8 saved state. Custom
  seeds and explicit portfolios retain their own order.
- The sparse path covers regular single-pool MXFP8 balanced experts with
  recomputation and unpadded flat routing up to 128 experts and top-8.
  Packed segment schedules and saved expert state stay on their existing paths.
- Explicit prior or predictor files, custom opening counts, disabling region
  coverage or disabling grouped mutations bypass automatic ranking.
  The ordinary final BF16 dW challenger, when enabled, remains separate.
  The packaged prior never selects a precision mode or publishes a winner.

The CPU [proposal planner](../rtx/autotune/_opening_plan.py) keeps early
controls, ranks legal schedules and verified multi-field changes, and
diversifies the first ten proposals. The two wide recompute cases use the
existing legal prequantized ping-pong control first. The original incumbent
still participates in deployment qualification. A failed fast seed can fall
back to the ordinary seed within the search budget. Scoring needs no sklearn
installation or network access. The median combined planning time was 110 ms
per FFN, excluding the one-time artifact read.

## Measurements

Each time is the median of four block medians in milliseconds. Speedup is
the median of the four paired ratios, so the two columns may divide to a
slightly different number. The final column reports a fresh reload for
variable timings or a second comparison with the control's affinity layout
forced in both arms. Every diagnostic passed the numerical checks.

| ID | Layer | Tokens | Width | Hidden | Old ms | New ms | Speedup | Diagnostic |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0 | Dense recompute | 18,432 | 2048 | 7424 | 17.219 | 16.951 | 1.017× | — |
| 1 | MoE 32 top-2 | 10,752 | 512 | 128 | 1.328 | 0.777 | 1.708× | pinned 1.713× |
| 2 | MoE 96 top-4 | 7,680 | 1536 | 128 | 2.298 | 2.204 | 1.043× | pinned 1.045× |
| 3 | Dense saved | 4,608 | 2048 | 6784 | 3.507 | 3.163 | 1.109× | repeat 1.110× |
| 4 | Dense saved | 7,680 | 1024 | 2944 | 1.340 | 1.302 | 1.029× | repeat 1.026× |
| 5 | MoE 32 top-8 | 6,144 | 2048 | 384 | 4.561 | 3.917 | 1.165× | — |
| 6 | MoE 32 top-2 | 7,680 | 2048 | 128 | 1.687 | 1.628 | 1.036× | — |
| 7 | Dense recompute | 7,680 | 2048 | 4352 | 3.998 | 3.886 | 1.029× | repeat 1.030× |
| 8 | Dense recompute | 12,288 | 2048 | 6016 | 9.163 | 9.009 | 1.017× | — |
| 9 | MoE 60 top-6 | 7,680 | 512 | 256 | 1.949 | 1.166 | 1.671× | pinned 1.667× |
| 10 | MoE 32 top-4 | 13,824 | 2048 | 384 | 6.707 | 6.177 | 1.086× | — |
| 11 | Dense saved | 13,824 | 1024 | 3840 | 2.941 | 2.807 | 1.049× | repeat 1.044× |

### Interpretation

- The first dense trial on IDs 0 and 8 fell from 81.62 and 42.63 ms to
  17.26 and 9.28 ms. These are candidate execution times. Search reached
  three and five trials instead of two each. Gate weight-gradient proposals
  won both. Cold wall time moved from 38.7 to 29.9 s and 24.1 to 24.7 s.
- All six sparse comparisons preserved expert sets on **215,040 token rows**
  across four batches. The worst per-tensor relative L2 difference across all
  12 cases was **0.317%**. Peak capture allocation changed by −3.00 to
  +2.27 MiB.
- ID 10 previously changed five assignments. The new guard compares hard
  sets after executing each candidate's own Sinkhorn forward on the input
  and a synthetic sample. It uses the deployed schedule during refinement
  and the fastest eligible protected control on a fresh search. Here it
  detected five differences, preserved the control's forward reduction,
  verified the result and remeasured it for four paired rounds. The repair
  added 3.47 s. The final speedup was 1.086×. This is a sampled safeguard.
  Unseen inputs near a tie can still be sensitive to floating-point order.
- The cold cost increased by 0.6% in total over the 24 successful first
  hits. The first attempt at ID 2's control had only one eligible affinity
  layout and wrote no paired affinity winner. A fresh control supplied the
  missing comparison. The rejected attempt is excluded from the cold total.
  Single cold timings include contention between the two searches. The
  smallest warm savings can take tens of thousands of calls to amortize.

## Test design and limits

The same twelve architectures from the [previous study](autotuning_promotion.md)
are held out from model fitting. They informed these changes, so this is a
regression panel. Each pair uses identical weights, inputs and gradients on
one of two local RTX 5090s. Torch 2.15.0+cu132, Triton 3.9 and CuTe DSL 4.9
were fixed. Each arm uses a fresh interpreter and independent caches,
16 trials and a soft 30 s per search, with automatic compile-ahead and
speculation depth five. Search time includes the first training call,
backward, confirmation, and worker shutdown. The replay verifies exact
winner IDs in another process, compiles the complete FFN with fullgraph
Inductor and times forward plus backward using CUDA graphs.

The ordering was ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds
between blocks. A win requires all four ratios above one and a median of
at least 1.015. Relative L2 must stay within 1% on each output, input
gradient and parameter gradient. Hard assignments must match as sets.
The independent repeats cover every case with more than 2% spread in
paired ratios. The pinned comparisons cover every differing affinity layout.
No attention, optimizer, communication or convergence measurements are included.

### Laptop probes

Four smaller shapes were attempted per GPU with the hardware gate overridden
only inside the benchmark. The 5070 Laptop had two identical selections,
one 1.018× saved-MLP win and an incomplete MoE comparison even after retry.
The 5060 Laptop had one identical selection. Two MoE cases lacked complete
eligible winners and one dense search had no eligible timing. The stability
requirements stayed in force. These results do not support changing either
laptop default.

## Reproduction

[Full panel, cold journals summary, per-batch errors and paired timings](autotuning_integrated.json)
include the source digest for each measurement. The main run used a frozen
snapshot. Later changes added journal continuation, a fast-seed failure
fallback and extra audit metadata. A [separate two-case check](autotuning_integrated_stock.json) with the
stock balanced preset measured 1.024× on ID 0 and 1.472× on ID 1.
Both passed with zero changed assignments and a maximum relative L2
difference of 0.168%. The preset allows a terminal BF16 dW trial and
uses its default seed and finalist policy. These two cases are excluded
from the primary aggregates.

To replay the primary experiment, use an empty study directory and idle GPUs
with the same software. This example schedules one arm at a time. The original
run used separate workers on the two cards. Each worker kept the order below
on its own card.

```bash
export STUDY=$(mktemp -d)
python - <<'PY'
from pathlib import Path
import json, os, subprocess, sys
root = Path(os.environ["STUDY"])
report = json.loads(Path("docs/autotuning_integrated.json").read_text())
cases = [r["case"] for r in report["rows"]]
(root / "panel.json").write_text(json.dumps(cases))
for c in cases:
    for arm in [a for a in c["order"] if a != "deep"] + ["replay"]:
        subprocess.run(
            [sys.executable, "-m", "benchmarks.quality_promotion", str(root),
             str(c["index"]), arm, "--integrated"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(c["board"])), check=True,
        )
PY
python -m benchmarks.quality_integrated collect "$STUDY" "$STUDY/report.json"
```

For independent checks, run `python -m benchmarks.quality_integrated diagnostics "$STUDY"`.
It creates fresh replay inputs for the printed mode and case ID. Run the same
replay command on the indicated GPU with `$STUDY/<mode>` as root, then collect
again. The `bundle` command converts the research archive under
`autotune_priors` to the runtime model without training manifests or board IDs.
