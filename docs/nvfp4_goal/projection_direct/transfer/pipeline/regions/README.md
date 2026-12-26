# Does progressive narrowing justify its cost on K512?

**Archived experiment. Progressive narrowing was dropped.** For these shapes I would stop at eight trials. All three policies got within 1% of the fastest observed screen for each shape before the first refinement. Budget beyond eight bought at most 0.08% on the screen. This comparison cannot tell us whether eight is optimal or whether narrowing pays for harder shapes.

## Two independent objections

- The design reviewer favored a geometry rule and a small fixed portfolio. A 170-SM card can cover 160 output tiles in one wave at 5,120 rows. At 8,192 rows the 256-tile grid already restricts the new family to persistent ping-pong. Geometry and the opening can explain the result without a learned search policy.
- The search reviewer found that a weak four-wide vector store could prevent an eight-wide store from ever being tested. Cross-family mutations were being filtered out even in the exploration budget. The [regression test](../../../../../../tests/test_projection_pipeline.py) makes the latter 20% faster synthetically. The first narrowing rule misses it in 64 proposals. Both the revised rule and the restored fixed portfolio with cross-family mutations find it. That 20% is a constructed counterexample.

My concern is the choice of algorithm. If every schedule still pays for redundant quantization or a global handoff, a better ordering of candidates cannot remove the cost. I would use profiles to test a different producer boundary before adding more knobs. A forward penalty still needs matching work removed from backward.

## Cold screens on HOME RTX 5090 GPU 0

All searches used new journals and fresh processes, K=N=512, the same input seed, a 24-second soft budget including compilation, warmup and checks, and a cap of 64 trials. The two new row counts were held out from the 4K opening design. The original policy went first at 5,120 and second at 8,192. The revision ran later. This is one card and one search per condition. Empty journals do not guarantee uniformly cold compiler caches.

| Rows | Policy and raw trials | Trials | Wall s | First trial within 1% | Best screen µs |
|---:|---|---:|---:|---:|---:|
| 5,120 | [Previous best three](region5120old0.json) | 38 | 24.04 | 2 | 7.172 |
| 5,120 | [Narrow](region5120new0.json) | 38 | 24.32 | 2 | 7.172 |
| 5,120 | [Narrow with revisits](region5120revisit0.json) | 39 | 24.65 | 2 | 7.171 |
| 8,192 | [Previous best three](region8192old0.json) | 34 | 24.30 | 5 | 10.245 |
| 8,192 | [Narrow](region8192new0.json) | 29 | 24.38 | 5 | 10.245 |
| 8,192 | [Narrow with revisits](region8192revisit0.json) | 38 | 24.34 | 5 | 10.245 |

Cumulative recorded trial time to the shared 1% threshold was 4.00–4.14 s and 6.93–7.07 s respectively. This is a retrospective screen statistic. The true optimum is unknown. Every exact hit issued zero trials. The revised algorithm reserves alternate exploration slots for mutations outside active regions. At 5,120 it reached the eight-wide store at trial 36, taking 7.189 µs.

## Independent compiled replay

[Fresh inputs and timing groups](replayregion0.json) compare the previous and initial narrowing policies. Control time divided by candidate time was 1.015× forward and 0.990× combined at 5,120, then 0.995× and 1.011× at 8,192. Each comparison used four interleaved groups, 4 s gaps, identical backward kernels within the pair, and output, gradient and RNG checks on three seeds. Both forward comparisons changed direction across groups.

At 5,120 the two cooperative stripe widths were each their policy's eight-trial winner. At 8,192 both eight-trial winners matched the regional finalist. The previous policy changed its store and prefetch settings later. Identical finalists were deduplicated. The revised 8,192 finalist has screen evidence only.

A stronger study would compare an independent fixed shortlist, a diverse search without pruning and narrowing at matched elapsed budgets across new workloads and devices. Isolate the effect of transferred candidates. Measure time to a shared independently remeasured frontier and setup payback at actual model reuse. The eight-trial prefixes here share the original searches and the two openings differ. Neither an independent static arm nor cross-device generalization was tested.

The previous best-three policy is active again. The two narrowing variants and their probe have been retired. The JSON files above preserve the trial histories. [The replay](../../../../../../benchmarks/verify_projection_regions.py) can still compare the archived finalists given this directory and a fresh output path.
