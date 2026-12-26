# Should kernel design start with a search space?

**Status — open to challenge.** A conditional space can make optimization reusable. Whether searching it pays is an empirical question for each family. The lead and every participating agent should form an independent view. Record the strongest objection and what observation would settle it. Preserve disagreements and failed ideas alongside successful results.

**First decision.** On [two held-out K512 grids](nvfp4_goal/projection_direct/transfer/pipeline/regions/README.md) a short opening was sufficient. The independent reviewers challenged both the need for more search and the risk of hiding useful coupled changes. Progressive narrowing was dropped. The timings support improving the opening and leaving alternatives reachable. They provide no evidence that a longer adaptive search pays on these grids.

## How to challenge this approach

- **Can a short list do the job?** Compare a fixed control, a small static portfolio, and a search guided by measured results. Give the searches the same starting information and wall time. Charge compilation and verification. Track exact cache hits separately.
- **Is the winning algorithm even represented?** Use a profile to estimate how much traffic, synchronization or redundant work the current design cannot eliminate. Test a different producer or consumer boundary when every candidate shares that cost.
- **Could the ordering hide an interaction?** Hold out whole shapes and hardware. Include coupled changes and compare against a larger sweep on a subset. A poor first tile is weak evidence against a family.
- **Does the gain repay setup?** Estimate the number of uses needed as added search seconds divided by independently confirmed seconds saved per call. If the denominator is zero or negative, extra search has no measured payback. Check expected reuse, cold and warm startup, compilation variance and model-level latency.
- **What would reverse the decision?** Specify the relevant tolerance and target workloads before looking at held-out results. Keep the simpler policy if extra complexity fails to deliver a repeatable advantage where it matters. Reject a biased prior when a new device, compiler or workload changes the ranking.

## Working hypothesis

Start with the numerical contract and the full operation a caller pays for. Define a family of legal implementations before writing a fast path. Implement the smallest meaningful set that distinguishes the hypotheses. Grow it when a profile identifies missing work or the best trials keep landing on a boundary.

## Before implementation

Write down the relevant choices in the family adapter or its design note. One workload may need only a subset.

| Decision | What to expose together | Evidence to collect |
|---|---|---|
| Grid and ownership | Tile M/N/K, warps, persistent versus ordinary launch, raster and grouped scheduling | Useful versus padded work, waves and last wave utilization |
| Loads | TMA, asynchronous copies or direct reads, swizzle, vector width, alignment and tail handling | Traffic per output, repeated loads and descriptor setup |
| Pipeline | Producer and consumer roles, cooperative versus ping-pong math, prefetch point, unroll and stage count | Shared storage by live range, barriers, register pressure and stalls |
| Preparation | Separate or joint pack, inline X or W or both, reuse by another consumer, dependent launch | Pack launches, overlap, repeated quantization per CTA and total bytes |
| Output | Direct stores, TMA store shape and slots, output or saved representation | Store bandwidth, buffer lifetimes, downstream conversions and peak memory |
| Compilation | Legal compiler settings and register limits that preserve the math contract | Compile time, generated instructions, spill traffic and whole-pass time |

Make legality executable and test it. Model inactive knobs canonically, so two encodings of the same code never consume separate trials. Keep cache keys sensitive to arithmetic, software, device, layout, phase and kernel revision. Prove bounds and alignment, barrier participation, phase ownership, output coverage and safe reuse. Keep unsupported variants out of dispatch. Keep a correct fallback.

## Prioritizing trials

1. **Measure a control.** Run the current path and check output, gradients and random draws where appropriate. Record setup and compilation separately from warm latency.
2. **Cover distinct implementations.** Retest compatible winners on new inputs. Include structurally different families. A new workload needs evidence of its own. Transfer the schedule, never its time.
3. **Prioritize without pruning.** Interleave mutations of measured winners with independent candidates from the portfolio. Allow changes across implementation families. Keep the exploration cadence fixed as the budget grows. Reject illegal combinations and duplicates. Avoid eliminating a family because an early trial was slow.
4. **Change related choices together.** Try a larger K tile with fewer stages, or a different producer split with a different prefetch point and buffering. Measure small reverse ablations on successful combinations when affordable. A single-axis loss cannot disprove a paired gain. Include failures and regressions in the trial journal.
5. **Revise the opening.** Use repeated winners, successful combinations, workload features and hardware to move high-value trials earlier. Keep biases inspectable, versioned and reversible. Compare cold and resumed search against the previous policy at equal elapsed budgets, including compilation. Record the first trial within a stated tolerance of the eventual best and the time to get there. Verify exact hits do no new trials.
6. **Qualify separately.** Rerun finalists on fresh inputs with matched controls in interleaved order. Verify compiled execution, replay and the consumer or full model where applicable. Record per-phase ratios, weakest group, memory and numerics. Changes to precision, optimizer or training data require separate evaluation.

A slower forward is eligible only when it actually supplies something backward consumes. First tune each phase independently within a saved layout. Then hold both gradient kernels and stream order fixed while removing the work transferred to forward. Require the matched backward saving to cover any forward penalty and the full pair to beat both controls. The [projection phase tuner](../rtx/autotune/projection_phases.py) implements that check.

## Examples in RTX

- [K512 legality and candidate generation](../rtx/configs/projection_pipeline.py), [search strategy](../rtx/autotune/projection_pipeline.py) and [measurements](nvfp4_goal/projection_direct/transfer/pipeline/README.md) show how a two-stage fully unrolled schedule moved into the opening. One-wave and persistent grids have different feasible sets.
- [Hierarchical FFN search](hierarchical_search.md) and [interaction studies](interaction_cohort.md) show how to test representative paths and coupled mutations. Use the existing family adapter and orchestrator where possible.
- [First-hit tuning](first_hit_autotuning.md) describes the runtime controls. The design principle applies to new work. Individual families retain their own documented coverage and defaults.
