# Overlap the second weight scan with the first square pack

Forward improved 7.6–8.6% at E128 and 6.5–9.7% at E64 relative to the previous NVFP4 implementations. The complete NVFP4 layer still misses 1.35× forward on all five H128 workloads below. E36 is nearest at 1.327–1.333×.

## Dynamic training

Both arms start from BF16 tensors. Inputs go through a fixed shuffled balanced permutation. The measured layer includes both weight layouts, current maxima, packed input scatter, both expert projections, SiTU, FP32 output reduction and all four gradients. The router, shared path, optimizer and compilation are outside these timings. The reference uses MXFP8 products in both directions. NVFP4 keeps square 16×16 4/6 weight scales, RHT16 and the original stochastic backward. All ratios are reference time divided by candidate time.

| Experts × capacity | Tokens / k / D | First bank | GPU | F vs old NV | F+B vs old NV | F vs MX | B vs MX | F+B vs MX |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 32 × 512 | 4096 / 4 / 512 | gate | 0 | 1.0004 | 1.0022 | 1.1058 | 1.0092 | 1.0446 |
| 32 × 512 | 4096 / 4 / 512 | gate | 1 | 1.0346 | 1.0139 | 1.1136 | 1.0169 | 1.0538 |
| 32 × 1024 | 8192 / 4 / 512 | gate | 0 | 1.0452 | 1.0161 | 1.2222 | 1.2024 | 1.2096 |
| 32 × 1024 | 8192 / 4 / 512 | gate | 1 | 1.0331 | 1.0101 | 1.2103 | 1.2324 | 1.2250 |
| 36 × 1280 | 7680 / 6 / 768 | gate | 0 | 1.0396 | 1.0109 | 1.3326 | 1.6491 | 1.5407 |
| 36 × 1280 | 7680 / 6 / 768 | gate | 1 | 1.0357 | 1.0143 | 1.3273 | 1.7088 | 1.5810 |
| 64 × 512 | 4096 / 8 / 1024 | gate | 0 | 1.0649 | 1.0247 | 1.1732 | 1.8205 | 1.5673 |
| 64 × 512 | 4096 / 8 / 1024 | gate | 1 | 1.0965 | 1.0343 | 1.1892 | 1.8412 | 1.5879 |
| 128 × 256 | 8192 / 4 / 768 | down | 0 | 1.0756 | 1.0346 | 1.0479 | 1.9316 | 1.5403 |
| 128 × 256 | 8192 / 4 / 768 | down | 1 | 1.0861 | 1.0431 | 1.0683 | 1.9673 | 1.5711 |

[GPU 0](or0.json) · [GPU 1](or1.json) · [Percentiles and group ranges](../scorecard.csv) · [Current gaps](../coverage.csv)

The first bank was locked before confirmation. Each run screened the prior plan and also tried packing before scatter if the prior plan scattered first. The faster forward control by the two screens is recorded in `control`. The nested `incumbent` timings compare against that control. The top-level groups use the existing MXFP8 winner. No phase is selected independently. NVFP4 beat the old NVFP4 control on 39 of 40 forward groups and all 40 joint groups. The E32 4K forward gain on GPU 0 was negligible.

Each pair uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps and 16 observations per arm. An observation averages 12 graph replays. Speedup is the reciprocal of the median group candidate/reference time ratio. The [preliminary GPU 0](ovf0.json) and [GPU 1](ovf1.json) screens supplied both packed banks to the layer externally inside the timed graph. Only the integrated comparisons above enter the scorecard.

## Why the new order helps

Previously, a single grid scanned X, gate/up and down. Both packs waited for the slowest scan. The [new kernel](../../../rtx/kernels/situ_overlap.py) scans one weight bank, finishes its exact FP32 outer factor, then interleaves two independent kinds of CTA. Some pack the first bank in both orientations. The others read the second bank in reverse and compute the token equalizers. A second reduction makes the remaining factors available before the last pack. There is an extra kernel launch, no cross-CTA spin waiting and no previous-step state. The same layout and arithmetic work for either bank order. The benchmark measures the net effect of the new order and overlap together.

[12 paired replays per phase on GPU 0](ovtrace.json) · [Plans and reference checks](ovtrace_configs.json)

| E / tokens | Old preparation µs | Overlapped preparation µs | Old forward µs | New forward µs |
|---|---:|---:|---:|---:|
| 128 / 8192 | 123.46 | 110.29 | 190.40 | 174.38 |
| 64 / 4096 | 80.26 | 73.63 | 155.33 | 148.02 |
| 36 / 7680 | 50.99 | 44.78 | 132.77 | 125.94 |
| 32 / 8192 | 32.75 | 28.96 | 79.42 | 75.98 |
| 32 / 4096 | 24.24 | 22.82 | 50.14 | 48.70 |

Preparation sums median durations for all scans, reductions, packs and input scatter. Forward is the median replay span. Each trace uses the prior scorecard order for the old schedule. The paired comparisons separately check the early-pack control. At E128, scanning down takes 17.25 µs, its reduction 1.25 µs, the mixed grid 52.34 µs, the second reduction 1.54 µs and the gate/up pack 26.42 µs. The two reductions together cost only 2.79 µs of a remaining 40.23 µs forward gap on GPU 0.

The [isolated screen](ov0.json) covers eight combinations of first bank, token scan timing and warp chunk size. All ten result tensors matched the original bytes on zero, tiny, ordinary and large inputs on all five workloads. Full-layer checks changed the inputs, weights, route weights and upstream gradient on three seeds. Outputs, all four gradients and the final CUDA RNG state matched the previous NVFP4 graph exactly. The [operator tests](../../../tests/test_situ_overlap.py) also cover offsets, partial gradients, compiled and eager equalization and graph replay.

The [E36 output reduction experiment](panelred1.json) varied vector width, lanes per token, thread count, panel width and gate exchange. The screen chose the register gate with two BF16 values per lane. The held-out paired forward ratio against the overlapped TMA control was 0.9999×. Keep the existing reduction.

## Autotuning

The [expert tuner](../../../rtx/autotune/situ_experts.py) adds `overlap_scan` to the square H128 search for full balanced scatter. It tests the mixed grid with direct dY scatter, the 64-slot transposes and the paired wide derivative. The initial schedule is unchanged. Larger searches can try the other bank first or pair either order with the register gate. The cache revision for square weights is 20. The default empty value retains the original joint peak scan. The mixed grid requires current factors, full slots, native adjoints and weights before scatter. It does not rely on state published by an optimizer.

[Eight-trial GPU 0 searches](ovtune0.json) selected an overlap schedule on all five shapes. All 40 trial checks passed. A second call returned the same configuration from cache and the search preserved the RNG state.

| E / tokens | First bank | Gate | Trial median F+B µs | Search s |
|---|---|---|---:|---:|
| 128 / 8192 | down | TMA | 433.08 | 14.53 |
| 64 / 4096 | gate | TMA | 412.85 | 13.08 |
| 36 / 7680 | gate | TMA | 385.33 | 14.33 |
| 32 / 8192 | gate | TMA | 223.46 | 12.44 |
| 32 / 4096 | down | TMA | 129.82 | 11.53 |

Search timings use eager graph captures. Only the independent fullgraph comparisons with locked choices above enter the scorecard.

The [held-out GPU 0 check](ovwinner.json) compared both E32 tuned choices directly with their locked plans. At 4K the tuner changed gate and bank order and reached 0.998× the locked joint throughput. At 8K it changed the down panel from full width to 256. Forward throughput fell 2.9%, backward rose 4.8% and the combined pass improved 2.1%. This is a joint-time tuner. It can spend forward time to improve the whole pass. The 8K choice measured 1.182× forward and 1.263× backward against MXFP8. It also misses both gates.

## Reproduction

Run from the repository root on idle SM120 boards. The study used two HOME RTX 5090s with Torch 2.15.0+cu132 and CuTe DSL 4.9. The prototype screen predates operator registration. The current probe uses the same tile geometries through the registered implementation. Its full mode also screens the early-pack control.

```bash
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_overlap "$out/ov0.json" 3 6 1 0 5
python -m benchmarks.probe_situ_overlap "$out/ovf0.json" 3 6 --full
python -m benchmarks.probe_situ_overlap "$out/or0.json" 1 0 5 3 6 --locked
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/ovtrace" python -m benchmarks.profile_situ_h128 "$out/ovtrace_configs.json" 3 6 1 0 5 --overlap
python -m benchmarks.report_situ_mx "$out/ovtrace.sqlite" "$out/ovtrace.json"
python -m benchmarks.probe_situ_partner_tile "$out/ovtune0.json" 3 1 6 0 5 --first-hit
python -m benchmarks.probe_situ_overlap "$out/ovwinner.json" 5 0 --winner "$out/ovtune0.json"
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.probe_situ_overlap "$out/ovf1.json" 1 0 5 --full
python -m benchmarks.probe_situ_overlap "$out/or1.json" 3 6 1 5 0 --locked
python -m benchmarks.probe_situ_panel_reduce "$out/panelred1.json" "$out/or1.json" 1
python -m pytest -q tests/test_situ_overlap.py tests/test_nvfp4_goal.py
```
