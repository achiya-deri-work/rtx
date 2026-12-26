# How much down-weight packing can overlap gate/up?

The [first pass](../gate/README.md) started every forward from BF16 weights and scanned both banks. Here the optimizer also writes **one BF16 maximum per 128 updated weights**. Forward reduces these summaries and the current input peaks, applies row equalization and fits fresh 16×16 4/6 grids. Both packed weight orientations are still produced in forward. The same RHT16 and MS-EDEN backward runs for every configuration. This path has different prerequisites from [preparing the entire quantized weights during the update](../../pair_peak/README.md).

## What is still on the critical path?

[Nsight Systems timings](trace.json) from HOME GPU 1 cover 24 compiled training replays per arm with the selected fresh-scan schedules. Times below are medians in microseconds. Down packing can begin after scatter but the device can only schedule its blocks as resources free up. The difference between its start and gate/up's start is measured on device. The forward span includes down projection and combine.

| Workload | Initial gate weight scan | Gate pack with remaining scans | Scatter | Gate/up GEMM | Down pack duration | Down pack start after gate start | NV forward span | MX forward span |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E32 D512 k4 8,192 | 6.5 | 9.6 | 7.0 | 21.4 | 5.7 | 16.2 | 68.6 | 86.7 |
| E64 D1024 k8 4,096 | 23.2 | 25.5 | 11.8 | 29.0 | 11.6 | 21.9 | 134.2 | 170.8 |
| E128 D768 k4 8,192 | 35.0 | 38.4 | 9.7 | 24.8 | 15.4 | 18.7 | 153.2 | 183.6 |

At E128 the first pass reads 48 MiB in roughly 35 µs, or 1.44 TB/s of useful payload. The down pack finishes about 9 µs after gate/up. Both observations favor reducing the scan traffic and testing **partial** overlap.

## Experimental search

The [CuTe grid](../../../../rtx/kernels/situ_published.py) packs 0, 1, 2, 3 or 4 quarters of the down bank before gate/up. The remaining tiles run on a separate stream with a dependency on the prefix and a join before down. The two grids have disjoint tiles even when traversal reverses. The four-quarter option uses the existing serial path. The two traversal directions give ten candidates. The [tuner](../../../../rtx/autotune/situ_published.py) evaluates forward and all four gradients at a fixed expert schedule. It checks byte equality and RNG state against serial preparation before timing. The existing default remains serial.

```python
from dataclasses import asdict
from rtx.autotune.situ_published import tune_published_situ_preparation
from rtx.experimental_situ_step import published_situ_experts

# Run once per shape and schedule before compile or graph capture.
result = tune_published_situ_preparation(x, gu, down, route, peaks, schedule=plan)
options = asdict(result.config)
y = published_situ_experts(x, gu, down, route, peaks, schedule=plan, **options)
```

Supply the two flat arrays of current BF16 absolute maxima in gate/up and down order. Refresh them after every update and checkpoint restore. The caller owns freshness. Use the ordinary fresh-scan path when these summaries are unavailable. The search applies to the routed branch alone.

[Search 0](search0.json) · [Search 1](search1.json) · [Reload 0](reload0.json) · [Reload 1](reload1.json). All 100 trials passed. Cold searches took 8.7–13.8 s per workload. All ten winners reloaded in fresh processes in 1.1–4.7 ms, preserving RNG and journal contents. The eager training graph used in search runs without the optimizer.

[Preparation screen 0](screen0.json) · [Preparation screen 1](screen1.json). The screen compares all splits in both orders for each gate under test. It covers just the preparation and gate/up region, with 24 observations per configuration and condition. Hot observations average 16 replays. Cold observations use one replay after a 256 MiB sweep. Updated observations first touch both weights with an in-place addition of zero. Only the comparisons below run real optimizer updates. All 17 buffers matched on four changed inputs and permutations, including zero and tiny weights.

## Selected plans on compiled expert updates

| H128, tokens | GPU, optimizer | Early | F vs serial | F+B vs serial | Update vs serial | F / B vs MX | Weakest F / B vs MX | F+B vs MX | Update vs MX |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| E32 D512 k4 4,096 | 0 AdamW | 100% | — | — | — | 1.191 / 1.007 | 1.175 / 0.999 | 1.071× | 1.026× |
| E32 D512 k4 4,096 | 1 Muon | 25% | 1.0001× | 1.0003× | 0.9988× | 1.202 / 1.018 | 1.193 / 1.017 | 1.080× | 1.016× |
| E32 D512 k4 8,192 | 0 AdamW | 25% | 1.0174× | 1.0038× | 0.9962× | 1.312 / 1.209 | 1.306 / 1.208 | 1.244× | 1.169× |
| E32 D512 k4 8,192 | 1 Muon | 25% | 1.0281× | 1.0103× | 1.0066× | 1.284 / 1.257 | 1.281 / 1.255 | 1.264× | 1.091× |
| E36 D768 k6 7,680 | 0 AdamW | 0% | 1.0019× | 1.0029× | 0.9993× | 1.458 / 1.686 | 1.449 / 1.678 | 1.612× | 1.385× |
| E36 D768 k6 7,680 | 1 Muon | 0% | 1.0209× | 1.0065× | 1.0011× | 1.443 / 1.761 | 1.439 / 1.757 | 1.659× | 1.234× |
| E64 D1024 k8 4,096 | 0 AdamW | 25% | 1.0380× | 1.0153× | 1.0021× | 1.411 / 1.851 | 1.402 / 1.846 | 1.693× | 1.262× |
| E64 D1024 k8 4,096 | 1 Muon | 25% | 0.9962× | 0.9986× | 0.9991× | 1.401 / 1.884 | 1.397 / 1.877 | 1.709× | 1.122× |
| E128 D768 k4 8,192 | 0 AdamW | 0% | 1.0143× | 0.9999× | 1.0012× | 1.314 / 1.993 | 1.302 / 1.982 | 1.716× | 1.251× |
| E128 D768 k4 8,192 | 1 Muon | 0% | 0.9775× | 0.9907× | 0.9971× | 1.278 / 2.034 | 1.276 / 2.034 | 1.721× | 1.098× |

**E36 and E64 cleared 1.35× against full MXFP8 in both directions, in all four groups on both boards.** The E128 bottleneck remains forward. E32 still misses both. E32 4K on GPU 0 retained serial packing. This comparison tests the current-summary path only. The existing optimizer-prepared results and the fresh-scan scorecard remain separate.

[All times, percentiles, weakest groups, paired and pooled ratios](timings.csv) · [AdamW](pair0.json) · [Muon](pair1.json). Peak allocated bytes above the capture baseline matched serial on nine of ten workloads. E36 GPU 0 measured 3 MiB more. At E128 the summaries occupy 576 KiB in both NVFP4 arms. The largest full-update win from the split search was 0.66% on E32 8K GPU 1. Several update gains were below zero. Keep this search opt-in, especially for short jobs. The GPU and optimizer vary together, so these results cannot isolate an optimizer effect.

### Intervening traffic

Reusing the E128 winners after touching 256 MiB between each update and the next forward improved forward over serial in all eight timing groups. This approximates intervening layers. It does not measure an entire decoder.

| GPU | Serial → selected forward p50 | F vs serial | F+B vs serial | Update vs serial | F / B vs MXFP8 |
|---|---|---:|---:|---:|---|
| [0, AdamW](cold0.json) | 157.65 → 150.58 µs | 1.048× | 1.014× | 1.005× | 1.304 / 2.002× |
| [1, Muon](cold1.json) | 157.54 → 152.42 µs | 1.035× | 1.015× | 0.999× | 1.281 / 2.047× |

### Measurement and reproduction

The [compiled comparison](../../../../benchmarks/compare_situ_publish_split.py) keeps the published serial schedules for E64 and E128 and the prior fresh-study GEMM and gradient configurations elsewhere. The serial control uses ascending traversal for E64 and descending elsewhere. Each pair uses identical model weights, fixed balanced assignments, seeds, clipping, optimizer and update count. Both NVFP4 arms refresh summaries on each update. MXFP8 uses all six grouped products. The FP32 reference checks the output and all gradients. Three changed updates check equality of the NVFP4 outputs, gradients, updated weights, optimizer states, norms and RNG progression, and verify the summaries against the current weights. The comparison also checks final NVFP4 states after timing. No learning claim follows from these synthetic updates.

Each arm runs six sequential update replays per observation, four observations per group and four groups in ABBABAAB, BAABABBA, BAABABBA and ABBABAAB order, with four-second gaps. GPU 1 swaps labels and build order. Pairs use the reciprocal median of candidate/control group median times. F+B uses the adjacent CUDA event intervals for each observation. Update includes forward, backward and expert optimizer. Router decisions, shared experts, other layers and the optional pressure sweep are outside timing. The two HOME RTX 5090s used Torch 2.15.0+cu132 with CuTe DSL 4.9.

```bash
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  flags=()
  opt=adamw
  ids=(3 6 0 1 5)
  pair=(3 6 0 1 5)
  if (( i )); then flags=(--reverse); opt=muon; ids=(6 3 5 1 0); pair=(3 6 0 5 1); fi
  python -P -m benchmarks.probe_situ_publish_split "$out/screen$i.json" "${ids[@]}" "${flags[@]}"
  python -P -m benchmarks.tune_situ_publish_split "$out/tune$i" "${ids[@]}"
  python -P -m benchmarks.tune_situ_publish_split "$out/tune$i" "${ids[@]}" --reload
  python -P -m benchmarks.compare_situ_publish_split "$out/tune$i" "$out/pair$i.json" "$opt" "${pair[@]}" "${flags[@]}"
  python -P -m benchmarks.compare_situ_publish_split "$out/tune$i" "$out/cold$i.json" "$opt" 3 --pressure "${flags[@]}"
done
nsys profile -o "$out/gatemap" -t cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node --export=sqlite python -P -m benchmarks.profile_situ_gate_pack
python -P -m benchmarks.report_situ_gate_pack "$out/gatemap.sqlite" "$out/trace.json"
python -P -m benchmarks.report_situ_publish_split | diff - docs/nvfp4_goal/quant_prep/published/timings.csv
python -P -m pytest -q tests/test_situ_{publish_split,published_grid,gate_pack,publish,step,published_report,published_model}.py
```
