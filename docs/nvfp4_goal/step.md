# Reuse H128 weight layouts during gradient accumulation

Both precisions can avoid repeating the weight conversion until an optimizer changes the weights. This helps the absolute update time for each one. With four microbatches and AdamW, NVFP4 gains 4.0–6.5% across four shapes. On E128 MXFP8 gains 12.3%, which narrows NVFP4's lead. These are synthetic expert updates with fixed balanced routes. A model may spend much of the remaining time on routing, shared experts, attention and optimizer work elsewhere.

## Expert layer timing

The same schedule as the [weight ordering study](derivative.md#weight-packing-order) is used where available. All NVFP4 cases use square weight quantization, RHT16, hidden route gradients, a balanced input scatter and dynamic weight scales. MXFP8 quantizes each orientation directly from BF16 and saves BF16 gate/up and expert outputs. Both arms retain both weight layouts, including scales. Each refresh is inside the forward timer. Per-token equalization, activation quantization, stochastic draws and all four gradients are inside the layer timings. The CUDA graphs replay fixed inputs and assignments here. The update study below changes the inputs across microbatches.

Each number is matched MXFP8 time divided by NVFP4 time. A pair passes only if **each direction reaches 1.35× in all four groups**. All eight shapes use H128. Capacity is tokens × k / experts.

| Local tokens | Experts | k | D | Capacity | 2 microbatches F / B | 4 microbatches F / B | Both pass at 4 |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 4,096 | 32 | 4 | 512 | 512 | 1.158 / 0.815 | 1.171 / 0.825 | No |
| 4,096 | 64 | 8 | 1024 | 512 | 1.332 / 1.535 | 1.372 / 1.536 | 3/4 forward |
| 7,680 | 36 | 6 | 768 | 1280 | 1.385 / 1.547 | 1.402 / 1.548 | Yes |
| 8,192 | 32 | 4 | 512 | 1024 | 1.253 / 1.057 | 1.276 / 1.058 | No |
| 8,192 | 64 | 8 | 1024 | 1024 | 1.734 / 1.925 | 1.798 / 1.927 | Yes |
| 8,192 | 128 | 4 | 768 | 256 | 1.220 / 1.426 | 1.274 / 1.433 | No |
| 12,288 | 36 | 6 | 768 | 2048 | 1.693 / 1.777 | 1.726 / 1.779 | Yes |
| 32,768 | 32 | 4 | 512 | 4096 | 1.718 / 1.716 | 1.737 / 1.717 | Yes |

[Two](step2.json) and [four](step4.json) microbatch records include schedule details, packed bytes, accuracy and all observations. [Scorecard](scorecard.csv) rows step2 and step4 report p50/p95/p99 and group ranges. After warmup, run ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. Each of 16 observations per arm averages 12 complete passes. Speedups use the reciprocal median of the four group time ratios. A workload runs on one HOME 5090 with paired measurements on that GPU. No H256 or single-microbatch result is replaced by these measurements.

[Another four-microbatch pass](stepwide.json) tried the paired wide derivative and vectorized gather on the four misses, swapping boards. At 4K tokens E64 reached 1.360 / 1.504 with only two forward groups passing. E32 reached 1.147 / 0.842 at 4K and 1.270 / 1.057 at 8K. E128 reached 1.270 / 1.474 at 8K. No additional workload qualified. These are fresh comparisons against MXFP8, so a small difference between boards cannot be attributed to the derivative alone.

For each workload and format, replays with seeds 700 and 701 replace the input, both weight banks, upstream gradient and token assignment. The output, dX, both dW, route gradient and post-backward RNG state match the corresponding dynamic path exactly. Minimum cosine over the initial synthetic FP32 comparisons is 0.9650 for NVFP4 and 0.9978 for MXFP8. Reuse preserves each format's own quantization error. This check does not establish learning quality.

## Expert update including AdamW

Four distinct microbatches, FP32 gradient accumulation, fused AdamW on FP32 masters, FP32 moments and copy back to BF16. Both fresh and reused paths run compiled microbatches inside a CUDA graph that captures the whole update. Each format uses the same data, weights, optimizer and random stream across its two arms. Three successive updates compare live weights, FP32 masters, summed gradients, optimizer state, RNG state and last-microbatch outputs and gradients exactly. Each arm then replays an equal number of updates and checks for finite state. The input and upstream gradient batches repeat. This is a time and state test.

| E / tokens | MXFP8 ms fresh → reuse | NVFP4 ms fresh → reuse | MXFP8 reuse gain | NVFP4 reuse gain | NVFP4 vs MXFP8 fresh → reuse | NVFP4 capture peak MiB fresh → reuse |
|---|---:|---:|---:|---:|---:|---:|
| 32 / 8192 | 1.298 → 1.224 | 1.150 → 1.102 | 1.059× | 1.040× | 1.135 → 1.115× | 140.1 → 143.5 |
| 36 / 7680 | 2.785 → 2.707 | 1.973 → 1.897 | 1.029× | 1.040× | 1.412 → 1.427× | 224.5 → 230.6 |
| 64 / 8192 | 6.143 → 5.859 | 3.698 → 3.495 | 1.048× | 1.057× | 1.662 → 1.677× | 409.0 → 422.5 |
| 128 / 8192 | 4.197 → 3.738 | 3.368 → 3.163 | 1.123× | 1.065× | 1.246 → 1.182× | 361.4 → 424.8 |

[Raw updates](step_update.json). Times are medians of 16 samples of four updates per arm. Ratios are medians of within-group ratios. The order above switches fresh and reuse and alternates which precision runs first. Capture peak is incremental allocated memory above resident parameters, inputs, masters and initialized optimizer states for that arm. It includes temporary buffers. The E128 packs themselves occupy 40.50 MiB NVFP4 or 74.25 MiB MXFP8 per layer. Holding these across a stack can be expensive. The optimizer benefits here require genuine accumulation. Increasing batch size merely to reuse weights would change the training comparison.

## Remaining costs

[Nsight Systems nodes](step_nodes.json) cover indices 3, 5 and 0 with 12 observations per phase. The isolated phases always run immediately after refresh and have different cache conditions from the paired timings.

- E128 at 8192 tokens spends 103.5 µs refreshing NVFP4 weights, 89.5 µs on forward after refresh and 249.0 µs on backward. MXFP8 takes 109.9, 120.3 and 354.4 µs respectively. In the four-microbatch comparison, NVFP4 forward needs to fall from 119.2 to roughly 113.0 µs. Removing 6.2 µs per pass from refresh alone would require saving about 25 µs per refresh.
- A [weight-only scan](step_scan.json) with 256-bit loads and packed unsigned maxima produced identical packed bytes. The standalone SM120a scan used 40 registers and zero local bytes. Even charging a refresh on every pass, forward gains were 1.1%, 1.7%, 2.7% for E128, E64 and E32. Joint gains were below 1% in all three. The candidate remains benchmark-only.
- At E32 D512, 4096 tokens, NVFP4 backward takes 94.8 µs and MXFP8 takes 73.8 µs. The four NVFP4 GEMMs total about 30 µs. The derivative alone takes 20.7 µs. Even a perfect weight refresh cannot recover the backward deficit.

## Experimental usage

Construct the callable once with the original BF16 leaf tensors. The window owns fresh packed buffers, independent of previous windows. Enter outside compilation. Compile the microbatch function if desired.

```python
from rtx.experimental_situ_step import SiTUExpertSchedule, SiTUExpertStep

plan = SiTUExpertSchedule(adjoint="paired_wide", packed_gather=True)
step = SiTUExpertStep(gate_up_weight, down_weight, schedule=plan)
optimizer.zero_grad(set_to_none=True)
with step:
    for x, route, dy in microbatches:
        step(x, route).backward(dy)
optimizer.step()
```

Use balanced (token IDs, route weights, inverse slots) tuples. The caller supplies any gradient normalization. A compatible saved-state MXFP8 configuration selects the control. A missing dX panel uses the full width to keep the layouts independent of capacity. Do not change weights or replace parameters inside a window. Eager calls check tensor versions and pointers. Compiled microbatches rely on the check at normal scope exit. Unsafe alias writes such as changes through .data can bypass tensor version checks. Rebuild the callable after replacing parameters. For manual CUDA graphs, capture the refresh as part of each whole update. Replaying a graph with only a microbatch after an optimizer step can read stale data.

## Reproduction

```bash
out=$(mktemp -d)
python -m benchmarks.compare_situ_step "$out/step2.json" 0 1 2 3 4 5 6 7 --periods 2
python -m benchmarks.compare_situ_step "$out/step4.json" 0 1 2 3 4 5 6 7 --periods 4
python -m benchmarks.compare_situ_step "$out/stepwide.json" 6 0 5 3 --wide --periods 4
python -m benchmarks.compare_situ_update "$out/step_update.json" 3 1 0 2
python -m benchmarks.probe_situ_weight_scan "$out/step_scan.json"
for i in 3 5 0; do
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$out/nodes$i" python -m benchmarks.compare_situ_step "$out/trace$i.json" "$i" --trace
    python -m benchmarks.report_situ_mx "$out/nodes$i.sqlite" "$out/stepnodes$i.json"
done
python -m benchmarks.score_nvfp4_goal "$out"
python -m pytest -q tests/test_situ_step.py
```
