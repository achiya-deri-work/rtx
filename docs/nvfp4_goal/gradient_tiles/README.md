# H128 SiTU expert gradients

Two changes to the incoming gradient improved complete **backward by 2.5–6.7%** over the [previous NVFP4 schedules](../partner_tiles/README.md) on the five remaining H128 shapes. The combined training pass gained 1.6–5.4%. All 24 paired groups favored the change for backward and combined time. No additional shape clears 1.35× in both directions. [Standalone coverage](../coverage.csv) stays at 19/30.

## Fixed schedules and FP32 combine

Each row uses a full balanced pool with expert width 128. Both NVFP4 schedules use dynamic scales, square 16×16 weights, 4/6 selection, MS-EDEN, RHT16, grouped input scatter and the previous 64-slot X/Z tiles. Only the backward schedule changes. The control in the last two columns runs all six products in MXFP8 and saves BF16 gate/up and expert output. We timed a separate pair for each control. Backward durations are medians in µs. Speedups use paired groups, so the ratio can differ slightly from dividing the displayed medians.

| Tokens | Experts / k / D | GPU | Old → new backward | B gain | F+B gain | F vs MX | B vs MX |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4096 | 32 / 4 / 512 | 0 | 90.14 → 84.45 | 1.067× | 1.048× | 0.984× | 1.025× |
| 4096 | 32 / 4 / 512 | 1 | 87.32 → 82.03 | 1.064× | 1.054× | 1.000× | 1.011× |
| 8192 | 32 / 4 / 512 | 0 | 153.38 → 149.82 | 1.025× | 1.016× | 1.158× | 1.194× |
| 7680 | 36 / 6 / 768 | 0 | 262.67 → 254.91 | 1.031× | 1.020× | 1.262× | 1.645× |
| 4096 | 64 / 8 / 1024 | 1 | 238.42 → 229.11 | 1.040× | 1.024× | 1.107× | 1.873× |
| 8192 | 128 / 4 / 768 | 1 | 229.61 → 217.24 | 1.057× | 1.037× | 0.982× | 1.979× |

[Fixed comparisons on GPU 0](dydirect0.json) · [GPU 1](dydirect1.json) · [All phase medians and p95/p99](layers.csv)

## Where the time went

* The [token transpose](../../../rtx/kernels/situ_token_tile.py) loads 16 BF16 values per lane with a 256-bit load when aligned, or two 128-bit loads. It folds the sign into the BF16 bits and transposes 64 slots × 64 channels through 8 KiB of shared memory. The 16-point butterfly and correction still operate in FP32. The previous tile covered 128 slots × 32 channels and staged 16 KiB in FP32.
* [Direct scatter](../../../rtx/kernels/situ_scatter_dy.py) writes the row payload to every expert slot once the four-value quantizer has made its decision. The intermediate scale remains in token order. After the global maximum is known, the [Z partner kernel](../../../rtx/kernels/situ_partner_tile.py) rounds four scales per lane and writes the same scale word to each destination. This removes one gather and the intermediate token-order FP4 payload and E4M3 codes. The BF16 source for dW is still needed.
* [Schedules](../../../rtx/experimental_situ_moe.py) expose the two changes independently through `dy_tile="64x64x256"` and `scatter_dy=True`. The transpose accepts padded slots. Direct scatter requires a full balanced permutation, native split adjoint and a 64-slot Z tile. Partial backward can bypass the paired pack. The square-weight [tuner](../../../rtx/autotune/situ_experts.py) uses version 18. The initial configuration and eight-trial budget are unchanged.

Median GPU 0 durations in µs across 12 Nsight Systems replays per phase. The last four columns are full backward spans. The transpose column compares the old and combined paths.

| Experts × slots | Token transpose | Old | Scatter only | Transpose only | Both |
|---|---:|---:|---:|---:|---:|
| 32 × 512 | 8.93 → 7.14 | 90.00 | 86.82 | 88.90 | 85.90 |
| 32 × 1024 | 17.36 → 13.15 | 154.50 | 155.20 | 150.58 | 151.12 |
| 36 × 1280 | 33.42 → 25.39 | 261.42 | 259.10 | 255.17 | 253.25 |
| 64 × 512 | 32.53 → 24.80 | 246.37 | 243.44 | 239.12 | 236.29 |
| 128 × 256 | 25.42 → 19.49 | 237.10 | 232.56 | 233.02 | 228.53 |

At 32 × 1024 the old gather took 6.24 µs. Direct scatter alone raised row casting from 16.03 to 20.96 µs and the Z partner from 6.77 to 8.91 µs. Unprofiled backward also slowed 0.9% with scatter alone. At 32 × 512 the cast stayed near 7 µs and eliminating the gather paid off on both boards. The tuner retains both choices.

[Trace](dytrace.json) · [Profiles and FP32 checks](dytrace_plans.json) · [Scatter alone on GPU 0](dyslot0.json) · [GPU 1](dyslot1.json) · [Twelve isolated transpose variants on GPU 0](dytoken0.json) · [GPU 1](dytoken1.json)

## First-hit selections at the BF16 layer boundary

The [new search](dy_first.json) completed all 40 trials on GPU 1. It selected the new transpose on all five shapes and direct writes on four. The only differences from the [previous eight-trial winners](../partner_tiles/partner_reseed.json) were these dY options. Each repeated lookup returned the cached winner and preserved generator state. Both searches used eager training graphs with FP32 combine. We then compiled the selected routed subgraphs with BF16 output and upstream gradient as in `BalancedMoE`. This boundary allows Inductor to remove a round trip through FP32. MXFP8 uses the same BF16 boundary and the previously screened configuration. These measurements do not represent a fresh eight-trial MXFP8 search.

| Tokens | Experts | GPU | Scatter | B vs prior | F+B vs prior | F vs MX | B vs MX | F+B vs MX |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 4096 | 32 | 1 | yes | 1.059× | 1.035× | 1.042× | 1.120× | 1.089× |
| 8192 | 32 | 0 | yes | 1.033× | 1.021× | 1.133× | 1.406× | 1.301× |
| 7680 | 36 | 0 | yes | 1.048× | 1.030× | 1.252× | 1.763× | 1.577× |
| 4096 | 64 | 1 | yes | 1.031× | 1.014× | 1.084× | 1.939× | 1.577× |
| 8192 | 128 | 1 | no | 1.019× | 1.006× | 0.983× | 2.088× | 1.561× |

All 20 groups favored the new backward selections. For E128 only three of four groups favored the new combined pass and the gain was below 1%. We do not attribute forward timing differences to a new forward kernel. The four larger expansions cleared the backward threshold in all groups. All five missed forward. At E128 the fixed graph spends 65.0 µs finding scales and 47.7 µs packing weights in forward. The remaining forward gap there is 50.3 µs. At E32 with 4K tokens the fixed backward gap is still 20.2 µs, larger than the 14.2 µs spent on both incoming gradient kernels combined.

[BF16 replays on GPU 0](dymodule0.json) · [GPU 1](dymodule1.json)

## Allocation and checks

Incremental peak allocated MiB during one fullgraph call on GPU 0, with inputs, weights, routing and incoming gradient already live. Three warmed repeats per arm agreed exactly. These are PyTorch allocations with graph capture disabled. They exclude allocator reservations, training state outside the call and any graph pool. Forward peak and retained allocation at forward exit were unchanged by the new schedule.

| Experts × slots | NVFP4 forward exit | Old → new NVFP4 peak | MXFP8 peak |
|---|---:|---:|---:|
| 32 × 512 | 25.13 | 51.19 → 51.19 | 102.12 |
| 32 × 1024 | 46.88 | 95.00 → 95.00 | 190.38 |
| 36 × 1280 | 73.59 | 153.29 → 152.97 | 349.10 |
| 64 × 512 | 66.00 | 141.75 → 144.38 | 356.38 |
| 128 × 256 | 77.75 | 145.13 → 145.13 | 348.38 |

[Allocation records](dymem0.json) · [Device and operator tests](../../../tests/test_situ_scatter_dy.py)

Both HOME GPUs are RTX 5090s running Torch 2.15.0+cu132 and CuTe DSL 4.9. Each pair uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Each of 16 samples per arm averages 12 full forward and backward passes. The held-out measurements use fullgraph compile and explicit CUDA graph replay. Both projections, dynamic weight preparation, packing, SiTU, combine, input gradient, both weight gradients and route-weight gradient are included. Router decisions, shared experts, optimizer and the rest of the model are excluded.

The transpose probes compare bytes under changing routes, signs, zeros, tiny and large values and invalid indices. Fullgraph checks compare against a synthetic FP32 reference and require exact NVFP4 output, gradient and RNG agreement over three changed seeds. The BF16 replays also changed assignments and recorded zero relative L2 differences for all gradients. No new convergence result is claimed.

## Reproduction

Run the following from the repository root with idle GPUs. The prior winner file supplies the matched historical control. To refit that policy, use the [prior study](../partner_tiles/README.md) with `--before-dy` and save its output as `partner_reseed.json` in the same temporary directory.

```bash
out=$(mktemp -d)
cp docs/nvfp4_goal/partner_tiles/partner_reseed.json "$out"
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_token_tile "$out/dytoken0.json" 5 0 1 6 3
python -m benchmarks.compare_situ_pack_tiles "$out/dyslot0.json" 5 0 1 --gradient
python -m benchmarks.compare_situ_pack_tiles "$out/dydirect0.json" 0 1 5 --direct
python -m benchmarks.profile_situ_gradient_memory "$out/dymem0.json" 5 0 1 6 3
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/dytrace" \
    python -m benchmarks.profile_situ_h128 "$out/dytrace_plans.json" --gradient 5 0 1 6 3
python -m benchmarks.report_situ_mx "$out/dytrace.sqlite" "$out/dytrace.json"
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.probe_situ_token_tile "$out/dytoken1.json" 6 3 1 0 5
python -m benchmarks.compare_situ_pack_tiles "$out/dyslot1.json" 6 3 5 --gradient
python -m benchmarks.compare_situ_pack_tiles "$out/dydirect1.json" 5 6 3 --direct
python -m benchmarks.probe_situ_partner_tile "$out/dy_first.json" 5 0 1 6 3 --first-hit
python -m benchmarks.compare_situ_pack_winners "$out/dymodule1.json" 5 6 3 --module-dy --root "$out"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_pack_winners "$out/dymodule0.json" 0 1 --module-dy --root "$out"
python -m benchmarks.report_situ_pack_tiles "$out"
python -m pytest -q tests/test_situ_scatter_dy.py tests/test_situ_partner_tile.py
```

The [phase CSV](layers.csv) labels the fixed comparisons `dydirect`, scatter alone `dyslot` and the BF16 selections `dymodule`. Suffixes identify GPUs. The two tile columns refer to the X and Z partner tiles. The [scorecard builder](../../../benchmarks/score_nvfp4_goal.py) uses only the fixed comparisons for primary coverage.
