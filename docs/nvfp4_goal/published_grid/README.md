# Dynamic H128 training with weight maxima from the optimizer

[E128 packed weight cache priority](priority/README.md) improved isolated AdamW expert updates by 1.8–1.9% at 8K tokens. At 32K the four-block decoder lost 0.16% with AdamW and 0.25% with Muon. Keep ordinary stores for training. The 8K forward target remains open.

[Complete decoder measurements](model/README.md) found a 0.42–0.79% gain from publication over rescanning on 124M and 166M models. Training metrics and checked optimizer states matched exactly. The larger precision change across the experts and attention projections gained 5.4–10.4% over MXFP8 with the initial router schedules.

The experimental [published_situ_experts](../../../rtx/experimental_situ_step.py) path reuses exact, current BF16 maxima from AdamW or Muon. One CuTe [grid](../../../rtx/kernels/situ_published.py) packs gate/up, packs down and scatters tokens. Both orientations of each weight are still produced in forward. The new path keeps dynamic 16×16 square scales, the 4/6 choice, RHT16, MS-EDEN backward and FP32 weighted combine. Public defaults are unchanged.

[Timing samples and percentiles](timings.csv) · [Intervening traffic](pressure.csv) · [Profile](bigH128time.json) · [Profile schedules](bigH128.json) · [Earlier scorecard](../coverage.csv)

## Measured expert updates

E64 uses 4,096 tokens, 64 experts, 512 assignments per expert, top-8 and D1024. E128 uses 8,192 tokens, 128 experts, 256 assignments per expert, top-4 and D768. Both have gated width 128. The four left ratios compare with full MXFP8. The final two compare with the previous NVFP4 schedule that rescans the entire weight banks. A pass requires every group to reach 1.35× separately in both forward and backward. Update includes the optimizer. These isolated balanced layers exclude the router, shared experts and other model work.

| Shape | GPU | Optimizer | F/MX | B/MX | F+B/MX | Update/MX | F/prior NV | Update/prior NV |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [E64](reg640.json) | 0 | AdamW | 1.376× | 1.853× | 1.677× | 1.265× | 1.093× | 1.012× |
| [E64](reg641.json) | 1 | Muon | 1.385× | 1.910× | 1.717× | 1.124× | 1.088× | 1.006× |
| [E64](reg64cross0.json) | 0 | Muon | 1.376× | 1.871× | 1.689× | 1.121× | 1.086× | 1.008× |
| [E64](reg64cross1.json) | 1 | AdamW | 1.370× | 1.911× | 1.710× | 1.274× | 1.089× | 1.012× |
| [E128](reg1280.json) | 0 | AdamW | 1.285× | 1.999× | 1.703× | 1.248× | 1.089× | 1.020× |
| [E128](reg1281.json) | 1 | Muon | 1.290× | 2.046× | 1.735× | 1.099× | 1.095× | 1.004× |
| [E128](reg128cross0.json) | 0 | Muon | 1.290× | 2.010× | 1.716× | 1.094× | 1.096× | 1.004× |
| [E128](reg128cross1.json) | 1 | AdamW | 1.289× | 2.053× | 1.738× | 1.251× | 1.091× | 1.022× |

**E64 passed all 16 immediate-reuse groups in both directions.** Its slowest forward group was 1.3526×. E128 missed forward in all 16 groups despite combined throughput of 1.70–1.74×. With the optimizer included, the new path improved NVFP4 update throughput by 1.16–2.15% for AdamW and 0.37–0.79% for Muon. These gains depend on the optimizer implementation. This test uses the [original producer harness](../../../benchmarks/compare_situ_publish.py) with five batched Newton–Schulz steps for Muon. Faster optimizers may shift the balance.

**Intervening traffic matters.** A 256 MiB FP32 buffer was read and rewritten after each update, outside the event windows for all arms. [E64 with AdamW](cold640.json) fell to 1.3492× forward with just one of four groups passing. [E128 with Muon](cold1281.json) measured 1.2272× with no forward pass. Respective backward gains were 1.858× and 2.057×. Full update gains over prior NVFP4 remained 0.95% and 0.50%. This diagnostic approximates other layers consuming cache. It cannot predict an entire model. The standalone 30-shape scorecard still charges a rescan on every call.

## Where time goes

The [Nsight Systems profile](bigH128time.json) traces 12 replays per phase on GPU 0 before the change. E128 took 167.2 µs forward. The first scan took 17.5 µs, its final reduction 1.2 µs, and the following mixed scan and pack 49.6 µs. The last gate/up pack took 25.2 µs. Token scatter took 10.6 µs, leaving about 63 µs for gate, down and combine. The E64 forward span was 135.4 µs. The first three kernels took 47.1 µs combined. These traces diagnose the layer without intervening updates. The timing table uses separate unprofiled runs with live updates.

A warp publishes the BF16 absmax of 128 current weights while writing the model copy. Round-to-nearest is monotone, so rounding the maximum agrees with taking the maximum after rounding for finite weights. The input scan also reduces these short summaries. Every call recomputes all outer factors. This saves a second read of 48 MiB at E64 or 72 MiB at E128 for a summary cost of 384 or 576 KiB respectively. That is logical traffic. The amount that would have reached DRAM depends on cache residency.

The grid assigns disjoint 64×64 tiles to weight packing and disjoint 16-warp groups to token scatter. Down is the last weight written by the optimizer and occupies the first CTA range. Gate/up occupies the next range. Token scatter occupies the final range. No CTA depends on another CTA in the grid. At E128 the selected order runs through each weight bank in reverse. At E64 it runs in ascending order. The E128 comparison also includes the corrected FMA gate, wide down stores and streaming derivative previously tested separately. E64 already used those options.

## Evidence behind the selection

* [Deferring just gate/up](screens/gdefA.json) saved 5–6 µs in E128 forward on GPU 1 but cost 17–19 µs in backward. The combined time regressed at all three tile heights.
* [E128 placement](screens/pubg0.json) and [E64 placement](screens/pubg1.json) favored separate contiguous ranges over fine interleaving. With identical published summaries on AdamW, [E128](screens/pubsep0.json) took 169.9 µs forward with separate launches and 149.0 µs for the reverse grid. [E64](screens/pubsep1.json) took 145.4 and 131.8 µs with the ascending grid. These eight-sample screens selected candidates. The table above reports independent registered runs.
* [AdamW](screens/panex0.json) and [Muon](screens/panex1.json) both favored 384-channel E128 output panels on forward. [Late input scanning](screens/lateG0.json) gave [mixed results](screens/lateG1.json). Producer [cache hints](screens/pcache1.json) were exploratory across different boards. The registered measurements use ordinary optimizer stores.
* The producer timing includes writing and refreshing summaries. The [measurement harness](../../../benchmarks/compare_situ_publish.py) compares all five outputs and gradients with an FP32 oracle. It then changes the input, balanced assignment and upstream gradient over three updates. The published and rescanned paths must agree exactly on output, route gradient, dX, both dW tensors, model copies, FP32 masters, optimizer state, gradient norm and generator state. After each update the maxima and factors must equal fresh reductions. Final state is checked again after the timed NVFP4 comparison. This is implementation validation on synthetic data. It does not establish model convergence.

## Contract

Call this path only with current optimizer summaries. Both flat BF16 tensors must hold one absmax per 128 consecutive BF16 weights. Their lengths are 2×E×D and E×D. A regular optimizer that does not publish them should use the rescan path. Refresh summaries on initialization, restore and every external weight mutation. Stale values cannot be detected from shapes. The caller supplies a full balanced routing permutation, a paired joint-scatter schedule with explicit dX panel, 128-aligned tokens and expert capacity, a 256-aligned model width and at most eight routes. The product E×D must be divisible by 1024.

The experimental entry point accepts the same BF16 parameters as the existing path. The caller owns compilation and capture. Use the schedule saved in the corresponding JSON and the same producer as the [optimizer tests](../../../tests/test_situ_publish.py).

```python
from rtx.experimental_situ_moe import SiTUExpertSchedule
from rtx.experimental_situ_step import published_situ_experts

schedule = SiTUExpertSchedule(**record["nv"])
y = published_situ_experts(
    x, gate_up, down, (ids, route_weights, inverse),
    (gate_up_maxima, down_maxima), schedule=schedule,
    reverse=record["shape"][0] == 128,
)
```

## Reproduction

Use two idle HOME RTX 5090s, Torch 2.15.0+cu132 and CuTe DSL 4.9. Each arm receives 24 warmup updates. Every pair has four groups in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps. The candidate is B. GPU 1 reverses graph construction and the order of control comparisons. Each arm has 16 event observations averaging six updates each. Reported speedups are the reciprocal median of group candidate/control ratios. The CSV includes empirical p50, p95 and p99. Forward plus backward uses the sum of both phases in each sample. Setup, autotuning and compilation are excluded. No new tuning of MXFP8 was performed. Both controls use the existing scorecard schedules.

Run the following for each GPU. The report command checks the archived measurements in this folder. The scratch directory contains the new raw samples.

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
gpu=$CUDA_VISIBLE_DEVICES
out=$(mktemp -d)
rev=()
if [[ $gpu == 1 ]]; then rev=(--reverse); fi
for opt in adamw muon; do
    suffix=
    if [[ $gpu-$opt == 0-muon || $gpu-$opt == 1-adamw ]]; then suffix=cross; fi
    python -m benchmarks.probe_situ_published_grid "$out/reg64${suffix}$gpu.json" 6 "$opt" --orders registered_forward --pair "${rev[@]}"
    python -m benchmarks.probe_situ_published_grid "$out/reg128${suffix}$gpu.json" 3 "$opt" --orders registered --pair "${rev[@]}"
done
if [[ $gpu == 0 ]]; then
    python -m benchmarks.probe_situ_published_grid "$out/cold640.json" 6 adamw --orders registered_forward --pair --pressure
    nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/trace" python -m benchmarks.profile_situ_large_banks "$out/profile.json" 3 6
    python -m benchmarks.report_situ_mx "$out/trace.sqlite" "$out/kernels.json"
else
    python -m benchmarks.probe_situ_published_grid "$out/cold1281.json" 3 muon --orders registered --pair --pressure --reverse
fi
python -m benchmarks.report_situ_published_grid
python -m pytest -q tests/test_situ_published_grid.py tests/test_situ_publish.py tests/test_situ_step.py tests/test_situ_overlap.py tests/test_situ_published_report.py
```

The [reverse patch](restore_prior.patch) restores the two prior training sources in a separate copy. The [D512 instructions](../training_tuning/full_n/README.md#earlier-source-checks) cover both this change and the earlier QKV work.
