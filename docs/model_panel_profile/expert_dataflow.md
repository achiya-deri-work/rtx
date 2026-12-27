# Preparing MXFP8 expert operands during NVFP4 forward

The most useful place to do extra work in forward was **the weight read**. A CuTe thread block reads BF16 weights once, packs one NVFP4 orientation for forward and independently builds the transposed MXFP8 operand for backward. In the routed experts, that change combined with either product strategy improved joint throughput by about 3–4.5%. End-to-end improvements were smaller.

[All timing groups, checks and screening data](expert_dataflow.json) · [Baseline implementation](projection_prep.md) · [Full training driver](../../benchmarks/expert_dual_pack.py) · [Frozen comparison](../../benchmarks/compare_expert_training.py)

## Which variant to use

- **Recompute** retains BF16 gate and up, then reconstructs the rounded SwiGLU product inside its derivative. The 303M model gained about 1.5% in the optimizer-inclusive run and saved 230 MiB. On the packed 62M stack the extra weight storage slightly exceeds the activation savings.
- **Packed** uses the same dual-format kernel on the BF16 SwiGLU product. It keeps the transposed MXFP8 product in place of the BF16 save and skips the corresponding quantization in the derivative. On 1B this had the best optimizer-inclusive timing, with an additional 566 MiB of peak allocation.
- **Current** is the existing grouped backward control. It keeps the smallest measured peak on 1B. Both candidates are available via [explicit expert preflight](../moe_precision.md#explicit-nvfp4-expert-training-preflight). The small full-model gains and the memory trade-off warrant keeping the public default unchanged.

All three use the current tensor-wide power-of-two outer scales, NVFP4 AMAX forward, BF16 model boundaries, top-4 routing, MXFP8 backward with independent block-32 scales, FP32 route gradients and the original FP32 combine. Forward weight packing runs on every measured batch. No stale cache, optimizer precision change or decoding from NVFP4 is involved. The study covers the three full-capacity synthetic stacks on the [five-model panel](README.md).

## Routed experts alone

Values above 1× are faster. A and B share the same balanced routes, BF16 model tensors and FP32 upstream gradients. Times include the gate and down projections, activation, combine, route gradients, backward GEMMs, weight preparation, final token reduction and all packing used by each pass. The individual phases have their own replays. The joint figure comes from alternating forward and backward in a single timed interval.

| Model | Forward prepares | Forward | Backward | Joint | Joint group range |
|---|---|---:|---:|---:|---:|
| Packed 62M | Weights | 0.953× | 1.124× | 1.023× | 1.022–1.028× |
| Packed 62M | Weights + product | 0.947× | 1.184× | 1.045× | 1.044–1.053× |
| Packed 62M | Weights + recompute | 0.955× | 1.162× | 1.030× | 1.028–1.039× |
| 303M | Weights | 0.961× | 1.051× | 1.016× | 1.015–1.016× |
| 303M | Weights + product | 0.942× | 1.092× | 1.030× | 1.029–1.032× |
| 303M | Weights + recompute | 0.962× | 1.078× | 1.032× | 1.030–1.033× |
| 1B | Weights | 0.927× | 1.103× | 1.030× | 1.030–1.031× |
| 1B | Weights + product | 0.909× | 1.134× | 1.040× | 1.040–1.040× |
| 1B | Weights + recompute | 0.922× | 1.125× | 1.041× | 1.041–1.042× |

Weights alone keeps the BF16 product. All paired arms matched the output and all four gradients exactly on two sets of inputs, including modified weights and dY on replay. These comparisons time a single routed layer with synthetic values and previously recorded indices. The full stacks below also run the router, attention and shared layers.

## Frozen full-model comparisons

Each pair shares the same model parameters. Routes are computed live. Each variant has its own forward and backward graphs with separate storage. Four input batches check loss, gradient norms and sampled gradient entries. The last batch is timed at fixed weights with optimizer work excluded. The ranges show the minimum and maximum of the four group speedups.

| Model | Variant | Forward | Backward | Joint | Joint group range |
|---|---|---:|---:|---:|---:|
| Packed 62M | Packed | 0.995× | 1.033× | 1.015× | 1.014–1.015× |
| Packed 62M | Recompute | 0.997× | 1.037× | 1.017× | 1.017–1.018× |
| 303M | Packed | 0.983× | 1.026× | 1.010× | 1.010–1.010× |
| 303M | Recompute | 0.992× | 1.024× | 1.012× | 1.012–1.014× |
| 1B | Packed | 0.974× | 1.029× | 1.006× | 1.006–1.008× |
| 1B | Recompute | 0.981× | 1.026× | 1.008× | 1.006–1.008× |

The 1B packed comparison used `PYTORCH_ALLOC_CONF=expandable_segments:True` for both arms after the default allocator ran out of memory during the second graph capture. Together both graph pools and the model reserved 28.52 GiB on retry. The 1B recompute pair used the default allocator. On 1B the paired test slightly favored recompute and the separate updating runs favored packed. The small difference, different allocation settings and different workloads leave the ranking unresolved. Peak changes in the next table come from single-model training processes using the same allocator.

## Training updates with AdamW

One process per row, 40 timed updates on changing batches after setup and warmup. Values are medians in milliseconds. Joint and full update medians come from the corresponding per-sample sums. Peak GiB counts PyTorch allocations during graph capture and warmup. The three schedules for each model used the same saved plan text, initialization seed and data seed. Speedup here is the control update time divided by the candidate update time.

| Model | Variant | Forward | Backward | Joint | With AdamW | Speedup | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Packed 62M | Current | 3.732 | 4.134 | 7.868 | 8.482 | 1.000× | 1.094 |
| Packed 62M | Packed | 3.765 | 3.992 | 7.758 | 8.372 | 1.013× | 1.122 |
| Packed 62M | Recompute | 3.767 | 3.978 | 7.744 | 8.354 | 1.015× | 1.101 |
| 303M | Current | 19.937 | 34.013 | 53.935 | 56.780 | 1.000× | 9.468 |
| 303M | Packed | 20.173 | 33.080 | 53.239 | 56.085 | 1.012× | 9.476 |
| 303M | Recompute | 19.986 | 33.165 | 53.125 | 55.965 | 1.015× | 9.243 |
| 1B | Current | 50.539 | 75.137 | 125.661 | 135.016 | 1.000× | 17.992 |
| 1B | Packed | 50.926 | 73.053 | 123.959 | 133.312 | 1.013× | 18.544 |
| 1B | Recompute | 51.435 | 73.358 | 124.809 | 134.166 | 1.006× | 18.238 |

The original control used one backward weight preparation launch per layer. Traces for both candidates showed zero such launches. Each recompute layer issued two dual packs and each packed layer issued three. No live allocation growth occurred over the timed updates. All losses were finite. For each run the captured loss equaled the uncaptured loss on the replay check. The largest absolute difference between the separately updated loss sequences and the respective controls was under 0.00070. These are short execution checks and do not establish convergence.

## What still costs more than the GEMMs?

The prior panel counted activation packing, the SwiGLU derivative and the FP32 route dot in preparation. That sum still exceeds the four expert GEMMs. The weight pack shown separately disappears from backward. Both strategies still pay for the route dot and packing X and dY. All times below are milliseconds per model backward from one trace per row. As in the earlier panel, when total traced durations exceed the median replay time, all durations are scaled down proportionally. Use the paired timings above for deciding between variants.

| Model | Variant | Weight pack | X and dY | Derivative | Route dot | Four GEMMs | Prep / GEMMs |
|---|---|---:|---:|---:|---:|---:|---:|
| Packed 62M | Current | 0.073 | 0.138 | 0.092 | 0.125 | 0.281 | 1.26× |
| Packed 62M | Packed | 0.000 | 0.134 | 0.069 | 0.093 | 0.284 | 1.04× |
| Packed 62M | Recompute | 0.000 | 0.135 | 0.074 | 0.092 | 0.280 | 1.07× |
| 303M | Current | 0.557 | 2.352 | 1.467 | 2.110 | 4.403 | 1.35× |
| 303M | Packed | 0.000 | 2.419 | 1.014 | 2.110 | 4.443 | 1.25× |
| 303M | Recompute | 0.000 | 2.459 | 1.157 | 2.086 | 4.386 | 1.30× |
| 1B | Current | 1.657 | 4.627 | 1.858 | 4.030 | 7.217 | 1.46× |
| 1B | Packed | 0.000 | 4.617 | 1.382 | 3.982 | 7.257 | 1.38× |
| 1B | Recompute | 0.000 | 4.649 | 1.535 | 3.996 | 7.200 | 1.41× |

## When does recomputation save memory?

Let each expert see C routed rows, with model width D and expert hidden width H. The two saved transposed weights together occupy 3DH × 33/32 bytes per expert, including one scale byte per 32 values. Dropping the BF16 product releases 2CH bytes. Replacing it with a packed product releases 31CH/32 bytes.

For these full panels, recomputation reduces the saved payload when **C > 1.547D**. Saving the packed product requires **C > 3.194D** for the same outcome. These thresholds predict changes in saved tensors alone. Temporary buffers, allocation rounding and which operation sets the peak also matter.

| Model | C / D | Added MXFP8 weights | BF16 product removed by recompute | Measured peak change, recompute | Measured peak change, packed |
|---|---:|---:|---:|---:|---:|
| Packed 62M | 512 / 512 | 49.5 MiB | 32 MiB | +7 MiB | +29 MiB |
| 303M | 2048 / 768 | 278.4 MiB | 480 MiB | −230 MiB | +9 MiB |
| 1B | 1024 / 1024 | 928.1 MiB | 600 MiB | +252 MiB | +566 MiB |

## Why other approaches lost

1. **Forward X transpose.** Reading each routed BF16 row to build Xᵀ reduced backward time but expanded work in forward. Quantizing both formats from the same BF16 tile improved the result. Even the best larger-tile 1B version achieved only 1.005× combined in the paired check, while retaining another 1.21 GiB across the 12 layers if the original X is also kept.
2. **Checked token map.** Emitting one INT32 token per slot from the existing gather was inexpensive. The paired joint change was 1.001× on 1B and 1.002× on 303M. Metadata checks account for little of the route gradient's total cost.
3. **Token-major output.** The combine kernel wrote an extra token-major copy and the backward warp shared one upstream gradient across four routes. Both large workloads lost time in the full backward pass too. A direct scatter from the down GEMM epilogue was not tested. It could remove the copy, while changing the GEMM store schedule.
4. **Fused route partials.** Computing partial dot products while packing gradient tiles, followed by a reduction, lost time even with X prepared early. The change in FP32 summation order also changed the route gradient slightly. The two retained variants keep the original reduction order.
5. **Weight refresh.** Moving the unchanged backward weight quantizer to forward was effectively flat on both large stacks. Omitting the refresh gives an upper estimate for reuse across accumulation steps. The winning single-read kernel includes the refresh. This experiment leaves AdamW untouched.

## Screening detail

Short alternating screens used eight samples per arm without four-second gaps. The final column is the largest relative L2 difference among the output and four gradients on two inputs. The [JSON](expert_dataflow.json) includes all 65 screens, including tile and stripe variants, and all subsequent paired validations. Short screens guide candidate selection.

- `map` saves a checked slot-to-token map. `x` adds the X transpose during the packed gather. `bx` produces the FP4 gather and MX transpose from BF16 directly. `g1` and `g4` change the number of block-32 groups per tile from two to one or four.
- `token` writes the alternate layout at combine. `stripe` changes feature traversal and `dot` fuses route partials into backward packing.
- `h` writes the transpose during activation. `bh` writes it during forward quantization and `bw` does the same for weights. `recompute` rebuilds the product during differentiation.
- `shift` pays for backward weight packing during forward. **`weights` excludes the refresh** and is only a reuse bound.

| Model | Screen | Forward | Backward | Joint | Maximum relative error |
|---|---|---:|---:|---:|---:|
| Packed 62M | `map` | 1.011× | 0.992× | 1.006× | 0 |
| Packed 62M | `x` | 0.789× | 1.062× | 0.942× | 0 |
| Packed 62M | `bx` | 0.876× | 1.047× | 0.973× | 0 |
| Packed 62M | `token` | 0.870× | 0.972× | 0.964× | 0 |
| Packed 62M | `h` | 0.963× | 1.026× | 0.993× | 0 |
| Packed 62M | `bh` | 0.963× | 1.040× | 1.004× | 0 |
| Packed 62M | `recompute` | 0.998× | 1.035× | 1.016× | 0 |
| Packed 62M | `dot` | 0.999× | 0.959× | 0.980× | 1.4e-07 |
| Packed 62M | `shift` | 0.895× | 1.126× | 0.989× | 0 |
| Packed 62M | `weights` | 1.000× | 1.122× | 1.041× | 0 |
| 303M | `map` | 0.997× | 1.006× | 1.003× | 0 |
| 303M | `x` | 0.823× | 1.071× | 0.968× | 0 |
| 303M | `bx` | 0.855× | 1.074× | 0.984× | 0 |
| 303M | `bx+g4` | 0.876× | 1.067× | 0.993× | 0 |
| 303M | `token` | 0.835× | 0.958× | 0.909× | 0 |
| 303M | `token+stripe` | 0.834× | 0.940× | 0.899× | 0 |
| 303M | `h` | 0.964× | 1.033× | 1.008× | 0 |
| 303M | `bh` | 0.966× | 1.034× | 1.011× | 0 |
| 303M | `recompute` | 0.997× | 1.025× | 1.015× | 0 |
| 303M | `dot` | 0.999× | 0.979× | 0.987× | 1.6e-07 |
| 303M | `x+dot` | 0.821× | 1.084× | 0.973× | 1.6e-07 |
| 303M | `shift` | 0.930× | 1.050× | 0.999× | 0 |
| 303M | `weights` | 0.995× | 1.052× | 1.029× | 0 |
| 303M | `bw+bx+bh` | 0.808× | 1.168× | 1.008× | 0 |
| 303M | `bw+bx+recompute` | 0.825× | 1.152× | 1.010× | 0 |
| 1B | `map` | 0.992× | 1.005× | 1.000× | 0 |
| 1B | `x` | 0.824× | 1.104× | 0.984× | 0 |
| 1B | `bx` | 0.851× | 1.102× | 0.996× | 0 |
| 1B | `bx+g4` | 0.872× | 1.100× | 1.005× | 0 |
| 1B | `token` | 0.836× | 0.967× | 0.916× | 0 |
| 1B | `token+stripe` | 0.837× | 0.988× | 0.926× | 0 |
| 1B | `h` | 0.957× | 1.023× | 0.999× | 0 |
| 1B | `bh` | 0.968× | 1.023× | 1.003× | 0 |
| 1B | `recompute` | 0.991× | 1.020× | 1.010× | 0 |
| 1B | `dot` | 0.996× | 0.974× | 0.981× | 1.7e-07 |
| 1B | `x+dot` | 0.824× | 1.102× | 0.982× | 1.7e-07 |
| 1B | `shift` | 0.865× | 1.106× | 1.000× | 0 |
| 1B | `weights` | 0.999× | 1.105× | 1.064× | 0 |
| 1B | `bw+bx+bh` | 0.788× | 1.263× | 1.038× | 0 |
| 1B | `bw+bx+recompute` | 0.802× | 1.252× | 1.042× | 0 |

## Reproduction

Measured on two local RTX 5090s, one GPU per workload, Torch 2.15.0+cu132, CuTe DSL 4.9, 23 December 2026. The baseline is the working tree including the [prior projection and panel changes](projection_prep.md) on top of `f5f2fec`. The 1B ran on GPU 1 and the smaller models on GPU 0. The paired order was ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Each speedup is the reciprocal of the median group ratio of candidate to control latency. These groups share conditions. Small differences may move with cooling and clocks.

Choose one idle SM120 device and a fresh directory. The commands below reuse a control plan and preserve each result in its own directory. The frozen comparison keeps both graph pools live and can approach the memory limit of a 32 GiB GPU on 1B.

```bash
case_name=moe768  # moe512, moe768 or moe1b
root=$(mktemp -d)
python -m benchmarks.expert_dual_pack control "$case_name" "$root/control" --prepare
python -m benchmarks.expert_dual_pack control "$case_name" "$root/control"
for mode in packed recompute; do
    mkdir -p "$root/$mode/$case_name"
    cp -a "$root/control/$case_name/"*winners "$root/control/$case_name/plan.txt" "$root/$mode/$case_name/"
    python -m benchmarks.expert_dual_pack "$mode" "$case_name" "$root/$mode" --repeat
    (
    if [[ "$case_name" == moe1b && "$mode" == packed ]]; then
        export PYTORCH_ALLOC_CONF=expandable_segments:True
    fi
    python -m benchmarks.compare_expert_training "$case_name" "$mode" "$root/control" "$root/$mode/paired.json"
    )
done
python -m pytest -q tests/test_expert_dual_pack.py tests/test_projection_expert_panels.py
```

Local screening scripts and original artifacts are in `autotune_logs/flow-1223/`. The reusable drivers cover the two retained options.
