# H128 routed SiTU backward on RTX 5090

See the [follow-up rotation study](../rotations/README.md) for updated H128 timings and training results.

All rows use SiTU with NVFP4 forward. The candidate uses NVFP4 MS-EDEN
backward with the hidden route gradient. The comparison uses the existing
fused MXFP8 backward implementation. These timings cover the routed experts,
including shuffled assignments, gather, combine and all four gradients.
They exclude routing decisions, the shared expert, the optimizer, compilation
and graph capture.

## Which schedule to try

For 128 hidden channels and hidden routing, the first tuning trial uses
`wide_route` through 512 slots per expert. It retains both derivatives in
registers and avoids writing FP32 dHidden. At larger capacities the first
trial uses `strips_wide` with a packed gather. Both choices are tested in
the quick search. The crossover depends on expert count and model width
as well as capacity. The tuner uses the combined forward and backward
time and stays within the selected numerical recipe. The untuned schedule
and default output-based route gradient are unchanged.

To use this search on an existing `BalancedMoE` or `ConstrainedMoE`, choose
`backend="nvfp4_situ_eden"` and `situ_route_gradient="hidden"` at construction,
then call `layer.autotune_experts_(x, tuning_policy=rtx.AutotunePolicy.preset("quick"))` before compilation.
See the [recipe](../../../situ_experts.md) for the route-gradient semantics.

## Fullgraph comparison

[Captured samples and plans](mx.json) use Torch 2.15.0+cu132, CuTe DSL 4.9
and HOME RTX 5090 GPU 1. The six shapes use the first schedule above to
measure the starting point without selecting the fastest run post hoc.
Each CUDA event sample averages eight fresh forward/backward pairs in
separate CUDA graphs. Four groups run ABBABAAB, BAABABBA, BAABABBA,
ABBABAAB with four-second gaps. A is the MXFP8 control. Times are pooled
medians in µs. Speedup is the reciprocal median of four within-group
candidate/control median ratios. Above one favors NVFP4 backward.
The memory columns are incremental PyTorch peak allocated MiB outside
the CUDA graph pool, excluding resident arguments.

| Tokens | D | Experts × slots | Top k | MX B | EDEN B | F | B | F+B | Peak MX | Peak EDEN |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 32×512 | 4 | 85.7 | 116.0 | 1.187× | 0.738× | 0.882× | 103.1 | 43.2 |
| 8,192 | 512 | 32×1024 | 4 | 183.6 | 193.5 | 1.083× | 0.949× | 0.990× | 192.1 | 95.0 |
| 3,072 | 768 | 36×512 | 6 | 149.0 | 153.6 | 1.118× | 0.969× | 1.020× | 158.6 | 63.2 |
| 7,680 | 768 | 36×1280 | 6 | 421.9 | 325.0 | 1.054× | 1.298× | 1.224× | 351.1 | 151.7 |
| 12,288 | 768 | 36×2048 | 6 | 770.8 | 499.3 | 1.011× | 1.545× | 1.368× | 540.3 | 237.3 |
| 4,096 | 1024 | 64×512 | 8 | 424.6 | 328.9 | 1.011× | 1.292× | 1.195× | 356.2 | 141.8 |

## Compared with the previous NVFP4 implementation

[Direct pairs](previous.json) compare with the
[previous plans](../adjoint/mx.json) on GPU 1. The new schedules won backward
in all eight groups. The larger comparison retains the 384-column dX panel.

| Tokens | Previous B µs | New B µs | B speedup | F+B speedup |
|---:|---:|---:|---:|---:|
| 4,096 | 124.7 | 115.9 | 1.077× | 1.050× |
| 7,680 | 338.8 | 328.7 | 1.031× | 1.024× |

The 4K case also recovered the memory cost of the previous split adjoint.
Output, dX, dGateUp, dDown and route gradients matched exactly on three
compiled replays with common RNG draws, changed inputs, and a partially
zero upstream gradient. The MXFP8 comparisons are performance tests.
There was no new training convergence run.

## What changed

- **Scaling.** A single scan and finish pair computes both corrected gradient
  maxima and the bound on weighted SiTU values. It uses the same FP32 outer
  factors, global reductions, stochastic draws and 4/6 quantization.
- **Gather.** The native split path assigns half a warp to a slot and moves
  four adjacent E4M3 codes per word. Padded and dummy slots emit zero.
- **H128 epilogue.** After projection, eight lanes own a complete hidden
  row. Each consumes 16 projected values for the route dot and both SiTU
  derivatives. The dX transform reads registers directly. The two dW
  transforms reuse the same shared-memory tile in sequence.

[Exploratory measurements](screen.json) are short screens without gaps.
The two shape indices refer to 4,096 and 7,680 tokens in that order.
The isolated gather, epilogue and tile arrays use µs. Graph comparisons use ms.

- Moving the two weight partners and X to forward (`dux`) cut 4K backward
  from 122.1 to 99.1 µs with fixed draws. Joint time rose from 179.7 to
  181.0 µs. At 7,680 tokens joint time rose from 497.4 to 518.4 µs.
  `du` moves weights only and `x` moves the X transpose only. The fixed-draw
  screen excluded RNG generation on both sides. An earlier compiled
  experiment moving the RNG call itself produced different gradients and
  was discarded. The eager screen also tried moving the weighted SiTU
  partner (`duxz`). No forward preparation change was adopted.
- Smaller grouped 64×128 and 64×64 dW tiles and changing raster order
  gave no consistent gain against 128×128. The original grouping stays.
- The dedicated fused projection and derivative helped at 4K. The separate
  derivative kernels with vectorized gather won at 7,680. See `compiled`
  in the screen for the complete comparisons.
- [Independent GEMM overlap](overlap.json) used isolated graph pairs
  on GPU 0 with split derivatives and full-width dX. For 4K, overlapping
  down dW and the hidden GEMM cut 12.26 to 10.38 µs. At 7,680 it cut
  26.76 to 22.67 µs. These runs start with ready operands. The 4K winner
  fuses the hidden GEMM with the derivative, and the 7,680 winner panels
  dX. No stream management was added to the operator.

## Cross-checks and remaining costs

The [GPU 0 repeat](recheck.json) measured 1.076× and 1.038× backward,
1.051× and 1.027× joint against the previous plans at 4K and 7,680.
Peak allocation at 4K fell from 51.2 to 43.2 MiB and was unchanged
at 7,680. The [GPU 0 tuning trials](tuning.json) selected the fused
epilogue at 4K and split at 7,680. The former selected a 16-column X
transpose instead of the measured 32-column starting configuration.
All 16 trials returned zero relative L2 for the output and four gradients.
A fresh Python process loaded both cached schedules without new trials.

[Current Nsight Systems nodes](post_nodes.json) and the
[previous trace](../adjoint/h128_nodes.json) use 12 replays per shape.
Backward dropped from 26 nodes to 20 at 4K and from 29 to 24 at 7,680.
At 7,680, the packed gather fell from 17.66 to 12.13 µs. The expert-local
transpose and rotation of the upstream gradient and X still take 50.43
and 47.92 µs, respectively. At 4K they take 11.98 and 11.74 µs. Even
removing both entirely would save less than the 30.3 µs event gap to MXFP8.
At 7,680 the remaining gap to 1.35× backward is about 12.5 µs.

The SiTU expert and dense suites passed 119 tests. Compute Sanitizer 13.2
memcheck passed 11 targeted cases with CUDA API reporting disabled. With
API reporting enabled, all 44 reports were reproduced by initializing Torch
and querying CuTe compute capability alone. CUDA Python probed driver entry
points for 13.3 through 13.5 on the 13.2 driver API. No device memory access
errors appeared in either run.

## Reproduce

Run from the repository root on an idle SM120 device. Replay uses the saved
candidate plans. For a new tuning search, call the layer method above.

```sh
report=docs/situ_experts/backward/h128
out=$(mktemp -d)
python -m benchmarks.compare_situ_experts "$out/mx.json" --route-gradient hidden \
  --plan-shapes --plans "$report/mx.json" --control fused_mx --memory --replays 8
python -m benchmarks.compare_situ_experts "$out/recheck.json" --route-gradient hidden \
  --plan-shapes --plans "$report/previous.json" --memory --replays 8 \
  --reference-plans "$report/../adjoint/mx.json"
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/post" \
  python -m benchmarks.profile_situ_experts "$out/post.json" --mode timeline \
  --shapes 0 1 --arms eden --plans "$report/mx.json"
python -m benchmarks.report_situ_experts "$out/post.sqlite" "$out/post_nodes.json"
python -m pytest -q tests/test_situ_experts.py tests/test_situ_eden.py
```
