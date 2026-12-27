# BalancedMoE on RTX 5090

[Full-layer and routed samples](moe_panels.json.gz) · [Tuning decisions](moe_tuning.json.gz) · [API and memory policy](../balanced_moe.md) · [Original profile](prepacked.md#where-balancedmoe-loses-time)

## Complete layer

The same BF16 inputs, weights and output gradients go through a learned router, top-4 routing, routed experts, combine and a shared expert. BF16 uses compiled batched GEMMs. Both RTX paths use MXFP8 in the shared expert and for routed backward. The format column names the routed forward precision.

E32 has 4,096 tokens, model width 512 and routed hidden width 128. E60 has 30,720 tokens at 768 / 256 and E100 has 25,600 at 1,024 / 256. Each shared expert has hidden width equal to the model width.

All speedups are compiled BF16 time divided by RTX time. The first four ratios use a shared expert tuned under graph replay. The direct column shows a separate run that tuned the shared expert by direct submission. Both runs score the complete layer under graph replay. Each has a paired BF16 control. The last column gives pooled median times for the graph-tuned comparison. F+B has its own timer.

| Case | Format | Forward | Backward | F+B | Inference | Direct tuning F+B | BF16 / RTX F+B (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| E32 | MXFP8 | 1.126× | 0.918× | 1.016× | 1.087× | 0.786× | 0.560 / 0.551 |
| E32 | NVFP4 | 1.094× | 1.094× | 1.060× | 1.044× | 1.021× | 0.626 / 0.591 |
| E60 | MXFP8 | 1.491× | 1.053× | 1.201× | 1.292× | 1.196× | 6.049 / 5.033 |
| E60 | NVFP4 | 1.376× | 1.231× | 1.289× | 1.246× | 1.302× | 6.257 / 4.856 |
| E100 | MXFP8 | 1.299× | 1.034× | 1.148× | 1.191× | 1.139× | 8.346 / 7.273 |
| E100 | NVFP4 | 1.268× | 1.252× | 1.256× | 1.257× | 1.259× | 8.612 / 6.854 |

For E32, the MXFP8 F+B ratios ranged from 1.013× to 1.021× over the four groups. Treat this as near parity. The NVFP4 groups ranged from 1.055× to 1.065×. Tuning the shared MLP for replay mattered particularly on E32 MXFP8. The direct run reached just 0.786×. Changing the timing mode can change several winning settings, so the comparison cannot assign that improvement to a single kernel.

Graph tuning also has a counterexample. E100 MXFP8 inference reached 1.190–1.192× over the four groups, below 1.254–1.259× after direct tuning. The README uses the same graph-tuning method for all six rows. For inference on this shape, try the public default `shared_measurement_mode="selected_direct"` first.

## Routed experts alone

The paired control here is the [previous MXFP8 training configuration](tuning.json.gz) replayed on the same checkout. Router assignments and weights stay fixed. The baseline saved the gated product on E32 and recomputed on E60 and E100. The new configuration saves the MXFP8 gated product and BF16 expert outputs, recomputes the gate/up projections for the FP32 derivative and prepares the route gradient and packed operands in panels. The measurement includes changes to the GEMM schedules. It excludes the shared expert and router solve.

| Case | Forward | Backward | F+B | Live after forward (MiB) | Training peak (MiB) | Route gradient relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| E32 | 1.476× | 1.472× | 1.454× | 10.06 → 26.06 | 94.44 → 116.19 | 8.49e-08 |
| E60 | 1.147× | 1.362× | 1.299× | 90.00 → 300.94 | 1037.19 → 1261.52 | 1.01e-07 |
| E100 | 1.135× | 1.275× | 1.233× | 100.00 → 325.78 | 1147.88 → 1446.88 | 9.96e-08 |

The output, input gradient and both weight gradients matched exactly in these trials. Live and peak allocations are incremental PyTorch allocated bytes above each warmed baseline. The panel storage check covers the two saved tensors only. Transient buffers can raise peak allocation by more than that limit. Multiply retained state by the number of layers live at once when planning a training run.

All three winners used a full group of experts, with 512 slots per route panel for E32 and 128 for E60 and E100. Testing smaller groups on the larger shapes did not produce a winner. The new shared MLP proposal changes the down-projection backend, quantizer and GEMM as a unit while retaining the backward settings. All six graph-tuned training winners used separate quantization with a 128-row GEMM tile. The 384-row proposal from the earlier study remains a challenger. The public default keeps extra expert storage disabled.

## Numerical differences

These relative L2 differences compare the complete low-precision layer to BF16 on synthetic inputs with random upstream gradients. They measure a different effect from changing the schedule at fixed MXFP8 precision above. The maximum gradient column considers each parameter separately. A small reference norm can amplify relative errors. These measurements do not establish convergence.

| Case | Format | Output | Input gradient | Logit-scale gradient | Maximum gradient | Inference output |
|---|---|---:|---:|---:|---:|---:|
| E32 | MXFP8 | 6.60% | 6.64% | 22.21% | 25.37% | 6.60% |
| E32 | NVFP4 | 8.58% | 7.44% | 126.28% | 126.28% | 8.58% |
| E60 | MXFP8 | 6.60% | 6.67% | 4.20% | 6.79% | 6.60% |
| E60 | NVFP4 | 9.11% | 7.70% | 130.24% | 130.24% | 9.11% |
| E100 | MXFP8 | 6.61% | 6.70% | 307.34% | 307.34% | 6.61% |
| E100 | NVFP4 | 8.59% | 7.50% | 491.11% | 491.11% | 8.59% |

## Reproduce

We used the [paired scorecard method](README.md) on the working tree based on `8b62454`. Each arm ran on the same board as its BF16 control. Board 0 ran NVFP4 and the fixed-assignment comparison, board 1 ran MXFP8. Each timing has four interleaved groups of four samples per arm with four seconds between groups. The shared MLP used separate training and no-grad searches. The MXFP8 routed training searches each finished 32 valid trials.

Run each format on an idle GPU. Set `fmt=nvfp4` and use a fresh output directory for the other format. To measure the direct control, pass `--shared-mode selected_direct` to both layer commands with a separate output directory. The last command replays the archived MXFP8 expert schedules independently of the shared MLP.

```bash
export CUDA_VISIBLE_DEVICES=0
fmt=mxfp8
out=$(mktemp -d)
export RTX_AUTOTUNE_CACHE_DIR="$out/cache"
python -m benchmarks.readme_bench --out "$out" --cases e32 e60 e100 --formats "$fmt" --tune
python -m benchmarks.readme_bench --out "$out" --cases e32 e60 e100 --formats "$fmt"
python -m benchmarks.profile_readme_moe --out "$out" --panels docs/readme_bench/moe_tuning.json.gz
```
