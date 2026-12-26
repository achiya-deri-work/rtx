# H128 routed SiTU backward on RTX 5090

The [follow-up study](../partners/README.md) pairs the operand packs
for each projection and measures the remaining gap on smaller workloads.

Use the [experimental hidden route gradient with RHT16](../../../situ_experts.md)
and enable autotuning to choose between the fused projection and the new
paired derivative. For D512 at 4,096 tokens keep the fused MXFP8 backward
if throughput is the priority. Changing precision is a user decision.

## Full routed expert measurements

Both arms use NVFP4 forward and SiTU. The control uses the fused MXFP8
backward with power-of-two outer factors. The candidate uses NVFP4
MS-EDEN backward. Each arm computes current maxima and includes gather,
combine and all four gradients. Fixed, shuffled routes exclude routing
decisions, shared experts, optimizer work and graph capture.

Backward times are in µs. F, B and F+B give speedups against the MXFP8
control. The last column compares backward against the
[previous RHT16 plans](../rotations/README.md) in a separate matched run.

| Tokens | D | Experts × slots | Top k | GPU | MX B | New B | F | B | F+B | B vs prior |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 32 × 512 | 4 | 0 | 87.2 | 109.5 | 1.177× | 0.797× | 0.928× | 1.010× |
| 3,072 | 768 | 36 × 512 | 6 | 0 | 152.4 | 147.5 | 1.116× | 1.035× | 1.064× | 0.995× |
| 8,192 | 512 | 32 × 1,024 | 4 | 1 | 185.2 | 171.9 | 1.092× | 1.077× | 1.082× | 1.037× |
| 7,680 | 768 | 36 × 1,280 | 6 | 1 | 423.8 | 295.6 | 1.055× | 1.432× | 1.306× | 1.035× |
| 4,096 | 1,024 | 64 × 512 | 8 | 1 | 428.7 | 293.3 | 1.001× | 1.469× | 1.295× | 1.042× |
| 12,288 | 768 | 36 × 2,048 | 6 | 0 | 768.7 | 452.8 | 1.012× | 1.699× | 1.452× | 1.055× |

The first two cases kept the fused projection. Their main change was
specializing transpose indexing on the known matrix width. Reversing
the order on GPU 1 gave 1.009× and 1.005× against prior RHT16. Treat
the D768 result as flat. The other four cases used the paired kernel.
The largest gain came at 2,048 slots per expert.

## How it works

With a separate hidden GEMM, the old schedule computed both SiTU
derivatives twice. One pass packed dX operands by row. The second
packed dW operands along expert slots. The new kernel computes the
route dot and both derivatives in one pass. A block of 256 threads
handles 32 × 128 values and keeps the two FP32 derivatives in 32 KiB
of shared memory. A block barrier separates the row stores from the
transposed reads. The second transform uses expert-local sign indices.
For 32 × 1,024 slots this removes 32 MiB of logical reads of dHidden
and the saved BF16 pairs. Actual DRAM traffic depends on cache reuse.

The [tuner](../../../../rtx/autotune/situ_experts.py) tries `paired` only
for H128, hidden routing and RHT16. It tries it first above 512 slots
or when packed routed X occupies at least 16 MiB. Smaller workloads
start with `wide_route`, which avoids materializing dHidden. The
previous split schedule remains available. Each of the first three
[five-trial searches](tuning.json) picked the reported starting plan.
A fresh process reloaded all three with zero trials. Tuning preserved
the CUDA RNG state. Larger rows report the initial plan.

## Remaining cost

The [before](pre_nodes.json) and [after](post_nodes.json) Nsight Systems
timelines report 12 replays per graph. For D512 at 8,192 tokens the two
derivative launches took 16.29 and 15.25 µs. The new single launch took
26.67 µs. Backward went from 22 to 21 nodes. Use the paired event
measurements above for speedups, since tracing changes timings.

At D512 and 4,096 tokens the current 20-node graph spends 23.58 µs in
the fused projection, derivative and route dot, 9.95 µs gathering and
transposing the output gradient, and 10.05 µs packing the input partner.
MXFP8 uses nine nodes. Reaching 1.35× needs another 44.9 µs here,
34.6 µs at D768 and 3,072 tokens, and 34.7 µs at D512 and 8,192 tokens.
Even eliminating the entire fused projection would fall short in the
smallest D512 case. The next opportunity is reducing the number of
operand preparation passes across both projections.

[Exploratory screens](screens.json) include derivative tile sizes, row
casts, hidden GEMM K sizes, transpose geometry and fused kernel variants.
The isolated derivative at 32 × 1,024 improved from 30.48 to 24.69 µs.
Wider casts, vector sign loads and a shorter K tile gave no consistent
full-path advantage. The fused variant IDs combine bits 1 for warpgroup
barriers, 2 for paired arithmetic, 4 for vector signs and 8 for unrolling.
In the width screen, `s` means static width, `v` means vector signs and
`gu32` means a wider gate/up tile. These quick screens omit cooling gaps.

## Verification and reproduction

[Timing groups and plans](paired.json) use Torch 2.15.0+cu132, CuTe DSL
4.9 and two HOME RTX 5090s. Each pair stayed on one GPU. After warmup
we ran ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second
gaps. A is the control except in `reverse_control`. Each sample averages
12 CUDA graph replays. Times are pooled medians. Speedups are the
reciprocal of the median of four within-group candidate/control ratios.

The previous plan used dynamic transpose widths. Compiled graph outputs
and all four gradients matched that control bit for bit for seeds 982,
1033 and 2015, including refreshed X and upstream gradients and a
partially zero gradient. This checks schedule equivalence. The
[earlier training study](../rotations/README.md) covers the choice
of numerical recipe. No new training run was used here.

The SiTU suites passed, including padded slots, partial gradients,
panel reuse and changing RNG on replay. Compute Sanitizer memcheck
reported zero device memory errors in 14 cases with API reporting
disabled for the [driver probes](../h128/README.md).

```bash
report=docs/situ_experts/backward/small
out=$(mktemp -d)
python -m benchmarks.compare_situ_experts "$out/timing.json" --plans "$report/paired.json" \
  --plan-shapes --route-gradient hidden --rotation-size 16 --control fused_mx --replays 12
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/post" \
  python -m benchmarks.profile_situ_experts "$out/post.json" --plans "$report/paired.json" \
  --plan-shapes --shapes 0 1 2 --mode timeline --rotation-size 16 --arms eden
python -m benchmarks.report_situ_experts "$out/post.sqlite" "$out/nodes.json"
python -m pytest -q tests/test_situ_experts.py tests/test_situ_eden.py
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 88 \
  python -m pytest -q tests/test_situ_experts.py -k 'paired or hidden_oracle'
```
