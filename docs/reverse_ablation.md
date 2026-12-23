# Finding useful two- and three-component tuning moves

These benchmarks use the training fold of the [interaction cohort](interaction_findings.md).
They run outside ordinary tuning and leave runtime winner caches alone. Each
replay times one training component on synthetic inputs with the archived
workload geometry. A ratio above one favors the candidate. A component win
does not establish a whole-model speedup.

## Where candidates come from

- **Winning move.** Rebuild the tuner's winning grouped proposal from its
  recorded parent and the adapter's ordered axes. Revert each component,
  including combinations of reversions.
- **Nearby alternatives.** Compare the winner with slower, timing-eligible
  routing schedules from the same search. Keep two or three changed knobs,
  including changes across groups that the search never proposed jointly.
- **Expert paths.** Walk improving parent links backwards from an expert
  winner. Combine disjoint scheduling changes. A recompute recipe counts as
  one choice even if it changes multiple fields. Inspect the field-level
  diff in the report before interpreting the result.
- **Transfer.** Replay expert paths on different training shapes with the
  same starting configuration. For routing, transplant promising settings
  into a different shape's tuned schedule and time that local winner too.
  The routing screen requires two input seeds, complete contrasts and at least
  1.5% improvement on every discovery pass. It excludes donor shapes and
  shapes already using the proposed settings.

## Reading a result

The adapter reconstructs the two endpoint IDs and rejects illegal schedules.
Every distinct legal schedule goes through the native numerical checks and
timing evaluator in shuffled order and then in reverse. A failed numerical
or unreliable timing result disqualifies the replay. Disabled settings can
collapse onto other schedules, for example Torch ignores CuTe metadata
thread counts. Those results can identify conditional choices but cannot
establish an independent interaction.

A triple gives three pair comparisons and one triple comparison. The report
contains the parent ratio, gains over every proper subset's fastest time
per pass, and gains over the fastest simpler schedule anywhere in that cube.
For transfers with an extra local control, use `vs_local` to check the tuned
baseline. The first expert transfer pilots measured only the cube. Empty
`vs_local` means no extra control was measured.

The screen requires a complete contrast and at least 1.5% speedup in
both timing orders over the fastest simpler schedule and any local winner
measured. Confirmation requires two distinct seeds on the same workload
and every measured pass must qualify. The strong tier requires at least
2% on every pass under those same conditions. The offline ranking gives
priority to more strong workloads, then more confirmed workloads. The
thresholds are search heuristics.

A negative pair interaction in milliseconds means that the joint
time is below the additive prediction. The triple contrast subtracts the
lower-order effects. A useful combination can also work through additive
gains. Repeated seeds on one shape count as one shape. Look for consistent
improvements on several shapes, then test search quality at matched tuning
cost on untouched architectures before considering a production change.

## Reproduction

Use a frozen SQLite backup of the cohort index as `$R/source.sqlite` and the
same RTX source snapshot as the archive. Set `CUDA_VISIBLE_DEVICES` to one
idle RTX 5090. Each manifest is created once. Use separate output directories
for the three experiments. The following commands illustrate one case per
manifest. Select indices from that manifest's `cases.json` and use a fresh
process for each replay.

```bash
python -m benchmarks.reverse_ablation "$R"
python -m benchmarks.reverse_ablation "$R" --index 0 --seed 19381
python -m benchmarks.reverse_ablation "$R" --index 0 --seed 28163

mkdir -p "$R/chains"
ln -s ../source.sqlite "$R/chains/source.sqlite"
python -m benchmarks.reverse_ablation "$R/chains" --chains
python -m benchmarks.reverse_ablation "$R/chains" --index 0 --seed 19381

# Run after at least one routing rule clears the discovery screen.
python -m benchmarks.transfer_mutations "$R"
python -m benchmarks.reverse_ablation "$R/transfer" --index 0 --seed 32107
python -m benchmarks.rank_mutations "$R" "$R/chains" "$R/transfer" > "$R/summary.json"
```

The summary reads completed JSON files only. Keep the worker logs for failed
or skipped attempts. Candidate IDs are local to a frozen manifest. Always
keep the manifest, its source snapshot and the original index with the timings.

## Live dashboard

Run `python -m benchmarks.mutation_dashboard "$R" --port 8777` and open
[the local dashboard](http://127.0.0.1:8777). The server binds to loopback.
For SSH access, forward local port 8777 to port 8777 on the training host.
The page polls every ten seconds. It reads completed replay files directly,
so it also works after the original aggregation process exits.

Select a mutation and a workload to compare both timing orders by seed.
Expand a timing row for the full schedule comparison. A confirmed workload
requires a strict pass on every measured replay and at least two distinct
input seeds. Identical effective changes recorded in different orders are
grouped. A new miss can remove confirmation. The live indicator describes
the dashboard connection. Check the last result time for data freshness.
**Save snapshot** downloads a self-contained copy of the current results.
