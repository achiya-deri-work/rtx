# Joint operand preparation for H128 routed SiTU

The [square weight experiment](../square/README.md) builds on this schedule
and tests a different numerical recipe for small experts.

The new schedule improved backward on all six original RTX 5090 workloads.
Three reached the 1.35× target against the fused MXFP8 backward. At width
512 and 4,096 tokens, the MXFP8 recipe still wins even including forward.

Use the [experimental layer](../../../situ_experts.md) with
`situ_route_gradient="hidden"` and `situ_rotation_size=16`. Call
`layer.autotune_experts_(x)` before compiling or capturing training.
For explicit schedules, `SiTUExpertSchedule.partner_fusion` accepts
`"none"`, `"down"`, `"gate_up"` or `"both"`. Manual schedules default to
separate launches. Fusion requires H128, 16-point rotations and packed
scales. It leaves the forward computation and the training recipe unchanged.

## Matched measurements

[Timings and schedules](paired.json) use fixed shuffled routes. Each
comparison includes gather, both SiTU projections, combine and gradients
for X, gate/up, down and route weights. Both recipes use NVFP4 forward
and current maxima. The candidate uses NVFP4 MS-EDEN backward. The
control uses the existing fused MXFP8 backward with power-of-two factors.
Router decisions, shared experts, optimizer and graph capture are outside
the comparison.

Backward times are pooled medians in µs, measured in the MXFP8 comparison.
The last column compares the new schedule to the
[previous RHT16 schedule](../small/README.md) in a second matched run.

| Tokens | D | Experts × slots | Top k | GPU | MX B | New B | F vs MX | B vs MX | F+B vs MX | B vs previous |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 32 × 512 | 4 | 0 | 87.3 | 104.8 | 1.178× | 0.833× | 0.955× | 1.044× |
| 3,072 | 768 | 36 × 512 | 6 | 0 | 152.0 | 140.5 | 1.116× | 1.082× | 1.095× | 1.036× |
| 8,192 | 512 | 32 × 1,024 | 4 | 1 | 184.2 | 167.7 | 1.100× | 1.099× | 1.100× | 1.016× |
| 7,680 | 768 | 36 × 1,280 | 6 | 1 | 422.8 | 286.8 | 1.062× | 1.462× | 1.329× | 1.014× |
| 4,096 | 1,024 | 64 × 512 | 8 | 1 | 426.0 | 281.5 | 1.004× | 1.518× | 1.322× | 1.034× |
| 12,288 | 768 | 36 × 2,048 | 6 | 0 | 762.5 | 448.7 | 1.006× | 1.705× | 1.451× | 1.009× |

Torch 2.15.0+cu132, CuTe DSL 4.9, two HOME RTX 5090s. A and B always
ran on the same device. After warmup the replay orders were ABBABAAB,
BAABABBA, BAABABBA and ABBABAAB, with four seconds between groups.
Each sample averaged 12 captured forward/backward pairs. Speedup is the
reciprocal of the median of four within-group median time ratios, B/A.
A is the control. All 24 groups favored the new backward over the
previous schedule. Treat the sub-1% gain on the largest case as marginal.

### Smaller batches

On GPU 1 the new schedule beat the [previous schedule](extra_versus.json)
on each additional shape. [MXFP8 backward](extra_mx.json) was faster on all
three, including the combined forward and backward. These comparisons
check the starting schedules with no additional tuning.

| Tokens | D | Experts × slots | Top k | B vs previous | F vs MX | B vs MX | F+B vs MX |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 512 | 32 × 128 | 4 | 1.070× | 1.088× | 0.650× | 0.795× |
| 2,048 | 512 | 32 × 256 | 4 | 1.050× | 1.129× | 0.660× | 0.805× |
| 1,536 | 768 | 36 × 256 | 6 | 1.050× | 1.272× | 0.785× | 0.955× |

### Holding tile sizes fixed

The [same-tile comparison](tiles.json) changed only `partner_fusion`
from `"none"` to `"both"`. Both arms used 32×16 tiles and had identical
peak allocated bytes on all three cases. Memory was measured separately
on compiled execution without graph pools, excluding resident inputs.
These figures cover one routed expert layer.

| Tokens / D | B speedup | F+B speedup | Peak in both arms |
|---|---:|---:|---:|
| 4,096 / 512 | 1.045× | 1.030× | 43.19 MiB |
| 3,072 / 768 | 1.041× | 1.026× | 65.22 MiB |
| 8,192 / 512 | 1.054× | 1.039× | 95.00 MiB |

This comparison used GPU 1. The earlier baseline used a mix of 16×16
and 32×16 tiles. The contribution of fusion depends on the tile choices.

## What the kernel combines

Each projection has two independent gradient products after its peaks
are known. The [CuTe kernel](../../../../rtx/kernels/situ_eden.py)
uses four disjoint ranges of blocks in a single grid. Two ranges finalize
gradient scales. The other two transpose, rotate and pack their respective
partners. One block works on one range, with 128 threads and enough
shared memory for the larger transpose tile. Each operand keeps its own
current maximum, random signs, stochastic scale draws and 4/6 decision.

- The down grid prepares route-weighted SiTU outputs and down weights.
- The gate/up grid prepares the interleaved gate/up weights and routed X.
- The hidden derivative and its reductions separate the two grids.
  Partial backward falls back to individual packs when a product is absent.

The [Nsight Systems traces](nodes.json) confirm two fewer launches for
each of the first three shapes. A 32-column launch uses 16,892 bytes of
dynamic shared memory and 55–56 registers per thread. Traced node times
are diagnostic. Use the event measurements above for comparisons.

| Tokens / D | Previous → new backward launches | Down grid µs | Gate/up grid µs | Time still needed for 1.35× |
|---|---:|---:|---:|---:|
| 4,096 / 512 | 20 → 18 | 6.51 | 13.87 | 40.2 µs |
| 3,072 / 768 | 20 → 18 | 8.08 | 23.52 | 27.9 µs |
| 8,192 / 512 | 21 → 19 | 9.23 | 23.25 | 31.2 µs |

## Tuning and alternatives

The main table measures the first candidate of the
[H128 RHT16 tuner](../../../../rtx/autotune/situ_experts.py). With a
packed routed input below 24 MiB it starts with both pairs and 32×16
tiles. For larger inputs it starts with just the down pair. That
threshold guides search. At 12,288 tokens, combining the gate/up pair
as well lost the small gain from the down pair. Other rotation sizes
and expert widths retain their prior search spaces.

[Five-trial searches](tuning.json) on the first three shapes preserved RNG
state, passed all 15 numerical checks and reloaded all three winners from a
fresh process without new trials. All selected both pairs. At D768 the
paired derivative led the fused projection by just 0.2 µs in the tuner.
On the [compiled replay](cached.json), that cached plan reached 0.983×
backward and 0.989× combined relative to the first candidate. The
small eager-graph lead did not transfer to compiled execution.

[Short screens](screens.json) omitted cooling gaps. In the path trials,
3 groups both projections with the original tile widths, 13 reverses
block order, 53 uses 32×16 for both, 1 combines only down and 52 combines
only gate/up with 32×16. In the route trials, 63 and 73 fold gradient
gather into scale rounding in two block orders. The extra work regressed
D1024. The cast trials tried eliminating the BF16 gradient intermediate
by gathering FP32 and converting in each route. That also regressed
multiple shapes. Both experiments stayed out of the implementation.
The isolated pack entries use 0 for down and 2 for gate/up. Variants
0–6 test the original order, reversed blocks, interleaving, constant
widths, 16 columns, 32 columns and vector sign reads, respectively.

## Numerical checks

The six matched comparisons checked the forward output and all four
gradients against the previous schedule for three RNG seeds. All were
bit-identical, including after refreshing the input and zeroing some
upstream gradients. This tests the change in schedule. The earlier
[rotation study](../rotations/README.md) covers training quality.
No new training run was used here.

The SiTU suites passed 141 tests, including exact operand bytes, scale
factors, RNG advancement, invalid route slots, partial gradients,
panel reuse and compiled graph replay. Compute Sanitizer memcheck
reported zero errors across seven focused cases, with API reporting
disabled for the [driver probes](../h128/README.md).

## Reproduce

```bash
report=docs/situ_experts/backward/partners
out=$(mktemp -d)
python -m benchmarks.compare_situ_experts "$out/mx.json" --plans "$report/paired.json" \
  --plan-shapes --rotation-size 16 --route-gradient hidden --replays 12 --control fused_mx
python -m benchmarks.compare_situ_experts "$out/previous.json" --plans "$report/paired.json" \
  --plan-shapes --rotation-size 16 --route-gradient hidden --replays 12 \
  --reference-plans "$report/../small/paired.json"
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/post" \
  python -m benchmarks.profile_situ_experts "$out/post.json" --plans "$report/paired.json" \
  --plan-shapes --shapes 0 1 2 --mode timeline --rotation-size 16 --arms eden
python -m benchmarks.report_situ_experts "$out/post.sqlite" "$out/nodes.json"
python -m pytest -q tests/test_situ_experts.py tests/test_situ_eden.py
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 88 \
  python -m pytest -q tests/test_situ_experts.py -k 'test_joint_operand_bytes or test_partner_fusion'
```
