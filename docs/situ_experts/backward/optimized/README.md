# Optimized SiTU routed backward on RTX 5090

The [expert grouping follow-up](../groups/README.md) compares smaller
expert groups and reverse packing against the schedules in this study.
The [derivative follow-up](../adjoint/README.md) measures wider H128 strips
and a fused H256 route reduction against these schedules and MXFP8.

At 30,720 tokens, NVFP4 MS-EDEN reached **1.520× MXFP8 backward**
and **1.363× forward plus backward**. Only this shape cleared 1.35×
backward. The smallest case still favors MXFP8.

Both arms use SiTU and NVFP4 forward. EDEN uses the opt-in hidden-width
route gradient. See the [recipe and numerical differences](../../../situ_experts.md).
The graphs include fixed shuffled balanced assignments, gather, combine and
all four gradients. They exclude route selection, shared experts, optimizer,
compilation and capture. These ratios apply to the routed experts only.

## Measurements

Times are pooled medians in µs. Speedup is the reciprocal median of four
within-group EDEN/MX time ratios using each arm's group median. The range
shows those four backward speedups. The last column is the additional time
to save to reach MX latency divided by 1.35, using pooled medians.

| Tokens | D | Experts × H | Top k | MX B | EDEN B | B speedup | Group range | F speedup | F+B speedup | Needed µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 32 × 128 | 4 | 87.6 | 133.1 | 0.658× | 0.658–0.659 | 1.174× | 0.813× | 68.2 |
| 7,680 | 768 | 36 × 128 | 6 | 426.4 | 368.2 | 1.159× | 1.156–1.160 | 1.034× | 1.123× | 52.4 |
| 15,360 | 768 | 60 × 256 | 4 | 882.9 | 662.7 | 1.330× | 1.316–1.335 | 0.990× | 1.209× | 8.7 |
| 30,720 | 768 | 60 × 256 | 4 | 1,905.5 | 1,254.1 | 1.520× | 1.514–1.529 | 1.077× | 1.363× | 0 |

[Paired samples and plans](paired.json) use HOME GPU 0, Torch 2.15.0+cu132,
CuTe DSL 4.9 and fullgraph Inductor. The [prior study](../README.md)
selected the faster MX backward control per shape, AMAX at 15,360 and
fused MX elsewhere. Each CUDA event sample averages five fresh forward
and backward pairs. After warmup the order was ABBABAAB, BAABABBA,
BAABABBA, ABBABAAB with four seconds between groups. A is MX.
These are within-session repeats. The H128 shapes also differ in width,
top k and expert count, so token count alone does not define a crossover.

## What changed

1. The row pack rounds FP32 token gradients to BF16 once. It uses the
   rounded values in registers and writes one BF16 copy for down dW.
2. The fused adjoint uses a separate shared-memory permutation for the
   route dot product. It redistributes the four-column reads across banks.
3. The down dW gather uses aligned 128-bit reads and guarded reciprocal
   refinement for 16-value groups. The grouped X transposition unrolls
   its two 16-value groups on the 32-column path.
4. The gate/up partner pack emits panel-major weights and scales. Each
   expert dX GEMM fills a reusable BF16 panel. The next kernel reduces it
   directly into the corresponding token-gradient columns before reuse.

| Tokens | [Original B vs MX](../pairs.json) | [First three changes](unpaneled.json) | Panel columns | [GPU 1 B without → with panel, µs](panel_effect.json) |
|---:|---:|---:|---:|---:|
| 4,096 | 0.637× | 0.658× | Full | Full only |
| 7,680 | 1.088× | 1.123× | 384 | 363.7 → 353.9 |
| 15,360 | 1.135× | 1.211× | 384 | 715.4 → 645.1 |
| 30,720 | 1.272× | 1.366× | 128 | 1,363.3 → 1,213.0 |

The first two ratio columns are separate sessions. The last column is a
direct comparison on the second card. The largest dX scratch shrank from
180 to 30 MiB, while peak incremental allocation stayed at 504.6 MiB in
both arms. Other live tensors determine the peak.

`SiTUExpertSchedule.dx_panel=None` seeds full width through 64 MiB or
above 32 routes. Otherwise it tries two to eight equal, 128-aligned panels,
targeting at most 48 MiB per panel where possible. Zero forces full width.
The tuner includes full width as a control. Four trials per larger shape
selected the panel widths above. This check used eager graphs. The timed
Inductor study retained the earlier non-panel choices, including the split
adjoint at 7,680. A [24-schedule screen](schedules.json) at 15,360 varied
panel width, dX and dW K tiles and scale packing. No alternative beat the seed.

## Remaining cost

[Nsight Systems on GPU 1](nodes.json) recorded 12 graph replays per shape.
The numbers below sum node medians in µs. Use the paired event timings
above to compare arms.

| Tokens | Adjoint and route dot | X prep | G gather and transpose | G cast and row pack | dX and combine |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 31.8 | 11.8 | 11.9 | 7.0 | 12.2 |
| 7,680 | 74.7 | 48.6 | 51.2 | 26.3 | 45.7 |
| 15,360 | 194.4 | 69.6 | 65.0 | 53.0 | 65.0 |
| 30,720 | 363.1 | 135.8 | 129.5 | 103.4 | 143.1 |

At H256 the adjoint still takes about 30% of the GPU span. A small
isolated screen of two or three stages, K unroll 1/2/4 and barrier or
staged scale reuse saved at most 1.1% there. The next candidate is to
reduce the shared-memory exchanges for the dot product and derivative.
At 7,680 the hidden GEMM and two derivative kernels cost 74.7 µs combined.
Closing 52.4 µs likely also requires reducing X and G preparation.

## Checks

At a common RNG state, compiled output, dX, both weight gradients and
route gradients matched the pre-integration hidden path bit for bit on
all four shapes. The three panel cases also matched full width on two
replays with changed inputs and upstream gradients. The focused suites
passed 130 tests, including padding, dummy slots, partial gradients,
misaligned inputs, both route policies and graph replay. No new training
convergence run was performed. The earlier learning results cover the
original recipe.

## Reproduce

From the checkout in the qualified environment, run

```bash
out=$(mktemp -d)
plans=docs/situ_experts/backward/optimized/paired.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_experts "$out/pairs.json" --route-gradient hidden --plans "$plans" --control previous_best --memory
CUDA_VISIBLE_DEVICES=1 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/timeline" python -m benchmarks.profile_situ_experts "$out/timeline.json" --mode timeline --arms eden --plans "$plans"
python -m benchmarks.report_situ_experts "$out/timeline.sqlite" "$out/nodes.json"
python -m pytest -q tests/test_situ_experts.py tests/test_moe_token_reduce.py tests/test_situ_eden.py
```
