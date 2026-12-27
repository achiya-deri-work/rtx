# MoE precision and constrained routing

See [prepared experts and CUTLASS 4.9](moe_prepared.md) for the current
training, timing and numerical results.

## Usage

```python
import torch
import rtx

# Fixed top-6 with a BF16 token projection that returns FP32 scores.
layer = rtx.BalancedMoE(
    768, 36, 128, top_k=6, shared_hidden_features=256,
    router_options={"affinity_precision": "bf16_fp32"}, device="cuda",
)
# Variable degree with 6 routes per token on average and one shared expert.
variable = rtx.ConstrainedMoE(
    768, 36, 128, min_routes=3, max_routes=16, mean_routes=6,
    shared_hidden_features=256, num_shared_experts=1, device="cuda",
)
x = torch.randn(3072, 768, dtype=torch.bfloat16, device="cuda")
y = variable(x)
```

The [fixed-K layer](balanced_moe.md) retains its existing precision defaults.
The [router guide](balanced_router.md) describes the optional arithmetic.
Autotuning can now try a warp-based row reduction, sharded columns, warp
order statistics, cached quota repair and CuTe metadata together on flat
pools from 2,048 rows with at most 128 experts and 32 routes, subject to
device geometry and normal legality checks. Search still measures alternatives.

## ConstrainedMoE

The experimental layer accepts one contiguous BF16 matrix `[tokens,D]`.
It uses a finite log-space KL-Dykstra relaxation, then detached expert
selection with quota-limited swaps. The implementation follows BiMoE's
bounded transport and repair policy. Shared expert count and width are
independent of route bounds. Each expert receives the same number C of
distinct real tokens. For 3,072 tokens, 36 experts and mean 6, C is 512.
`mean_policy="nearest"` rounds N × mean / E to the nearest feasible integer
capacity. `"exact"` rejects fractional capacities. An infeasible pool raises.

`layer.router(x)` returns token IDs and FP32 weights in expert order
`[E,C]`, plus inverse slots and a mask of shape `[N,max_routes]`. Invalid
inverse slots are -1. The weights on each token's selected routes sum to
one and differentiate through transport. The hard schedule is detached.
CUDA defaults to `repair_execution="adaptive"` and checks coverage on
device before each iteration. The first four rounds skip diversity hashing.
The default limit is 64 rounds. Exhaustion triggers a device assertion.
Warm up on the capture stream before recording an outer CUDA graph. The
adaptive path requires the routing extra. Use `repair_execution="fixed"`
for the fixed CUDA budget. CPU exits early. Independent packed pools
and expert autotuning are still specific to BalancedMoE. Use
`backend="torch"` on CPU for a small portable reference.

## Grouped expert precision

On SM120, set `backend="nvfp4"` on either layer for both routed projections.
The shared experts stay MXFP8. Input width D and expert width H must be
multiples of 128. Execution pads capacity to 128-row tiles internally.
The grouped ping-pong GEMMs use E2M1 values, block-16 E4M3 scales and
per-operand power-of-two outer scales computed over the grouped tensors.
The epilogue applies both outer factors. Gate and up meet in FP32 SiLU
and multiply, followed by BF16 rounding. The combine uses FP32.
The gate quantizes each token once before routing the packed blocks.
`nvfp4_gate_scale="four_over_six"` optionally changes block selection for
X and gate/up weights. Down always uses the default amax rule.
Backward retains BF16 preactivations, gated products and expert outputs
and uses independently packed MXFP8 dX and dW with a straight-through
derivative. This path can cost
more memory than the prepared MXFP8 layer. The normal path has a fixed
schedule. MXFP8 routed configuration overrides are unsupported.

### Explicit NVFP4 expert training preflight

For AMAX SwiGLU on the [three measured full top-4 panels](model_panel_profile/expert_dataflow.md),
`BalancedMoE.autotune_experts_` can compare the current implementation with
two single-read weight packing schedules. Run this on a representative input
before compilation. Router and shared layers have separate tuning controls.

```python
policy = rtx.AutotunePolicy.preset(
    "quick", allow_saved_moe=True, max_extra_saved_bytes=64 << 20,
)
result = layer.autotune_experts_(x, tuning_policy=policy, output_dir="autotune_results")
print(result.config, result.timings_ms, result.extra_saved_bytes)
```

The budget is the increase in saved tensor bytes **per layer**, relative to
the BF16 product baseline. It excludes transient graph pools and scratch.
Zero allows a net saving. Both candidates keep transposed MXFP8 weights.
`recompute` reconstructs the BF16 product inside the derivative. `packed`
retains the transposed MXFP8 product. The preflight measures joint compiled
training graphs against the current path and checks the FP32 output and
four gradients for equality. A cache hit reinstalls the plan when the method
is called again. Unsupported shapes, disabled permission and forward-only
calls keep the current path. No plan is stored in the state dict.

For an explicit functional selection, pass
`training_plan="recompute"` or `training_plan="packed"` to
`nvfp4_routed_experts` on a supported training panel. This bypasses the
preflight memory budget. Inference always uses the normal schedule.

`rtx.nvfp4_routed_experts(x, gate_up, down, route)` accepts BalancedRouter
metadata and produces the FP32 routed sum before shared addition. Its
corresponding keyword is `gate_scale="four_over_six"`. The
constrained layer uses the same grouped projections internally. Its
`backend="mxfp8"` uses MXFP8 for both directions.


## Initial RTX 5090 measurements before prepared NVFP4

20 December 2026 · Torch 2.15.0+cu132 · CuTe 4.9 · [Raw samples and errors](moe_precision.json.gz)

BalancedMoE, D768, E36, K6, H128, router width 64, one flat pool,
no shared experts. Fullgraph Inductor and manual CUDA graph replay.
Forward uses no grad. Training includes forward and all gradients, excluding
optimizer and compilation. All variants share inputs, BF16 weights and
upstream gradient. The projection weight uses a nonzero normal initialization
with standard deviation 0.02 to exercise actual choices. Optimized MXFP8
uses prepared ping-pong experts. We pin the schedules for both comparisons.

| Configuration | 3072 forward µs | 3072 training µs | 9216 forward µs | 9216 training µs |
|---|---:|---:|---:|---:|
| Untuned router, prepared MXFP8 | 972 | 1610 | 2230 | 4187 |
| Combined routing kernels, prepared MXFP8 | 408 | 919 | 1491 | 3075 |
| Same with `bf16_fp32` | 400 | 893 | 1452 | 2991 |
| Same with `bf16_projection` | 425 | 916 | 1451 | 2988 |
| Same with `bf16` | 395 | 888 | 1448 | 2981 |
| Combined routing kernels, grouped MXFP8 control | 422 | 988 | 1560 | 3568 |
| Combined routing kernels, NVFP4 forward | 422 | 1008 | 1563 | 3582 |

The combined configuration uses the existing warp QB, CuTe metadata,
8-item cached quota repair with early exit, warp rows and eight column
shards in both directions. The large improvement is relative to the pinned
untuned router. A previous first-hit search could already find these kernels.
The new opening makes this combination available earlier. The two grouped
rows use the same unfused projection and activation boundaries and retained
BF16 state. They isolate the change in forward format. The prepared
implementation uses a different data path. Neither grouped variant beat it.

### Numerical screen

One random draw per shape. The reference is the second row above.
Errors are relative L2 on the compiled layer. Overlap is the fraction of
token-expert pairs shared with the reference in a separate eager router
call. Eager and compiled reductions can differ near ties.

| Policy | Eager route overlap, 3072 / 9216 | Output error | Input gradient error |
|---|---:|---:|---:|
| `bf16_fp32` | 100% / 100% | 0.0023% / 0.0027% | 0.096% / 0.091% |
| `bf16_projection` | 99.64% / 99.76% | 7.65% / 6.23% | 7.92% / 6.38% |
| `bf16` | 99.49% / 99.61% | 9.33% / 8.09% | 9.53% / 8.24% |
| Grouped MXFP8 | 100% / 100% | 1.76% / 1.76% | 1.26% / 1.27% |
| NVFP4 forward | 100% / 100% | 24.47% / 24.51% | 15.54% / 15.53% |

The mixed projection's router weight gradient error was 0.319% and 0.257%.
The FP32 result avoids rounding each latent before normalization. The
other two modes traded much more output error for little incremental
speed here. A previous unit-outer-scale NVFP4 screen had 30.3% output
error at 3072 tokens. Small initial weights frequently reach the minimum
normal block scale without an outer factor. These tests do not measure
convergence or ConstrainedMoE performance.

### Reproduce

Run on an idle SM120 GPU. A slots run the combined FP32 router reference.
Each B slot runs all alternatives once, reversing their order between groups.
Each sample averages 16 calls. Four groups follow `ABBABAAB`, `BAABABBA`,
`BAABABBA`, `ABBABAAB` with four-second gaps. The table uses median times.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.moe_precision results3072.json --tokens 3072
python -m benchmarks.moe_precision results9216.json --tokens 9216
python -m pytest -q tests/test_constrained.py
```
