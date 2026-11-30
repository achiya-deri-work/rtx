# RTX Blackwell

**Distribution:** `rtx-blackwell` · **Import:** `rtx` · **Licenses:** Apache-2.0 and BSD-3-Clause (vendored FA4)

Bias-free MXFP8 and NVFP4 linear layers for NVIDIA RTX Blackwell, with a
persistent, composable GPU autotuner. Dynamic model tensors remain BF16;
kernels quantize operands internally and accumulate with the required FP32
precision.

**[Read the documentation](docs/README.md)** ·
[Quickstart](docs/quickstart.md) · [API reference](docs/api.md) ·
[Troubleshooting](docs/troubleshooting.md)

## What is supported?

| Frontend | Forward | Backward | Torch-side dynamic tensors |
|---|---|---|---|
| `rtx.MXFP8Linear` | MXFP8 E4M3/E8M0 | MXFP8 | BF16 |
| `rtx.NVFP4Linear` | NVFP4 E2M1/E4M3 + policy-dependent FP32 outer scales | MXFP8 | BF16 |

Both replace **bias-free BF16** `nn.Linear` modules, not arbitrary linears.
They support dynamic training/inference, prequantized-weight inference, and
fully prequantized inference. Leading dimensions are restored at output;
positive ragged shapes use logical padding.

Native kernels target **SM120/SM121** on Linux. SM110/Jetson Thor and datacenter
Blackwell are outside this implementation's scope. This remains a development
project: read the [release checklist](docs/release_checklist.md) before treating
local qualification as a released support guarantee.

### BF16 attention for SM120

`rtx.flash_attention` supports training with dense and packed inputs, grouped
query heads, causal masking, and optional per-query zero-value sinks.
[API, supported shapes and laptop measurements](docs/flash_attention.md)

## Install from this checkout

Supported stacks are Torch **2.15.0+cu132** or **2.14.1+cu132**, TorchAO **0.18.0**,
and `nvidia-cutlass-dsl[cu13]==4.7.0`. Python metadata requires 3.11+.
The requirements include PyArrow, Apache TVM FFI, CUDA Python, NumPy and Einops.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
rtx-autotune probe
```

Use `requirements-torch214-cu132.txt` in a separate environment for Torch
2.14.1. A bare package install cannot choose the required CUDA-local Torch
wheel for you. See [installation](docs/installation.md).

## Train

```python
import torch
import rtx

layer = rtx.MXFP8Linear(128, 256, device="cuda", autotune="cache")
x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16,
                requires_grad=True)
compiled = torch.compile(layer, fullgraph=True, dynamic=False)
compiled(x).float().square().mean().backward()
```

Use `NVFP4Linear` for NVFP4 forward and MXFP8 backward. Its dynamic default
is current JIT-regional scaling with independent X=5/W=4 row groups.
Tensor-delayed, block-only and tensor-current policies remain explicit options.
See the [NVFP4 constructor guide](docs/nvfp4_linear.md) for their numerical
tradeoffs and packed-weight restrictions.

To convert selected existing modules, use
`convert_to_mxfp8_training` / `convert_to_nvfp4_training`.
Training conversion preserves source parameter objects; selected biased modules
fail preflight. [Conversion guide](docs/model_conversion.md).

## Inference and PTQ

```python
dynamic = rtx.MXFP8Linear(128, 256, device="cuda", autotune="cache").eval()
with torch.inference_mode():
    packed = dynamic.to_quantized_weight()
    y = packed(x.detach())                    # dynamic X, packed W
    xq = rtx.quantize_mxfp8(x.detach())
    yq = packed(xq)                           # both packed
```

Whole-model PTQ uses `rtx.quantize_(model, rtx.MXFP8WeightOnlyConfig(), ...)`
or `NVFP4WeightOnlyConfig`. “Weight-only” describes persistent storage:
activations are still quantized for the low-precision GEMM. Packed modules
are inference-only; keep your BF16 source checkpoint for future training.
[Inference and checkpoint guide](docs/inference.md).

NVFP4 PTQ supports opt-in MSE/local-Hessian weight calibration, bounded
activation-statistics collection, and offline model-quality policy selection.
See [quantization policy](docs/quantization_policy.md). Accuracy selection is
separate from kernel schedule autotuning; existing defaults remain unchanged.

## Autotune

Linear defaults use bounded balanced first-hit search: exact cache lookup,
then up to 16 trials / 30 seconds of search budget on a miss, with confirmation
and persistent winners. These budgets do not interrupt an in-flight compiler.
`autotune="cache"` forbids searches; `"off"` selects explicit/portable settings.
Compilation is still lazy in both modes.

For explicit per-shape investment, supply a tuning policy. Its presets are
`quick` / `balanced` / `thorough` / `extensive` (8 / 16 / 32 / 64 trial caps):

```python
policy = rtx.AutotunePolicy.preset(
    "balanced",
    search_schedule="progressive",
    cache_behavior="refine",
    finalist_rounds=2,
)
layer = rtx.MXFP8Linear(
    768, 3072, device="cuda", autotune="balanced", tuning_policy=policy,
    autotune_cache_dir=".rtx-cache",
)
compiled_layer = torch.compile(layer, fullgraph=True, dynamic=False)
y = compiled_layer(x)  # A new shape may tune; compatible later calls reuse it.
```

The same policy API applies to `NVFP4Linear`. `refine` allows a compatible
lower-effort cache entry to gain more trials; `reuse` accepts the existing
winner without extending its search. Progressive search and paired finalist
confirmation above are explicit options, not current defaults. Time limits are
soft admission deadlines and can stop search before the trial cap. Warm each
required forward/backward shape before explicit CUDA graph capture. Effort
levels express investment, not a guarantee of near-optimal speed; learned
priors remain research opt-ins. Start with the [first-hit setup and evidence](docs/first_hit_autotuning.md), or see the [effort guide](docs/autotune_effort.md)
for cache compatibility, qualification boundaries, and per-pass budgets.

The reusable `rtx.autotune` framework includes conditional spaces, staged
validation, random/model/local search, bandit allocation, durable residual
journals, resumable campaigns, ask/tell workers, and CSV/Parquet exports.
[Runtime and dataset workflow](docs/autotuning.md) ·
[Framework extension reference](rtx/autotune/README.md).

Ordinary default-mode `torch.compile` automatically retains each compiled
working set independently of the runner LRU and shares compatible ordered
FP32 reduction workspaces. Users do not allocate scratch, manage RTX streams,
or add cleanup scopes. CUDA graphs are optional; when enabled by the application,
they own captured resources and retire duplicate preparation scratch automatically.
[Memory ownership and cleanup](docs/execution_resources.md).

## GLU / recomputed MLP feature branch

- `MXFP8GLU`: fused gate/up + SiLU/GELU/ReLU; BF16 or MXFP8 output;
  **forward only**. [Guide](docs/mxfp8_glu.md).
- `MXFP8MLP`: two-kernel forward, packed MXFP8 hidden connection, BF16 output,
  fully recomputed first-order backward. Supports `from_linears`, explicit
  `autotune_`, and revisioned JSON policies. [Guide](docs/mxfp8_mlp.md).
- `NVFP4MLP`: fused FP32 SiTU gate/up epilogue, NVFP4 projections and recomputed
  MXFP8 backward, with an on-chip packed MXFP8 hidden connection. The current
  materialized path uses four CUDA launches, not two. [Guide](docs/nvfp4_mlp.md).

GLU/MLP default to tuning off. Opt into per-shape first-hit tuning with
`autotune="balanced"`, `tuning_policy=rtx.AutotunePolicy(...)`, and
`autotune_cache_dir=...`, or use explicit `autotune_` before compile/capture.
Automatic `MXFP8MLP` selection requires its MXFP8 precision policy; `NVFP4MLP`
has its own whole-workload tuner. GLU remains forward-only.
These feature APIs are not in the stable wildcard-export surface.
**Known blocker:** the optional packed-down MLP schedule faults on
M=K=H=O=1; the conservative default passes. Read the
[numerical stress report](docs/mxfp8_mlp_numerics.md).

## Balanced MoE

`BalancedMoE` is an experimental MXFP8 SwiGLU MoE with one shared expert,
fixed K distinct routed experts per token and equal scheduled expert loads:

```python
import torch
import rtx

moe = rtx.BalancedMoE(
    384, 32, 320, top_k=4, shared_hidden_features=256, device="cuda",
)
model = torch.compile(moe, fullgraph=True, dynamic=False)
x = torch.randn(8, 1024, 384, device="cuda", dtype=torch.bfloat16)
y = model(x)  # BF16 [B,T,384] -> same shape; independent routing per sample
y.float().square().mean().backward()
```

Tuning and cache reuse are automatic. Optional `autotune="quick"` reduces
startup effort; `moe.autotune_(x, effort="thorough")` prepares all components
before compilation. Packed inputs use `model(x, cu_seqlens=cu)` with 2D X.
No caller scratch/stream management. [Layer guide](docs/balanced_moe.md) ·
[Runnable training example](examples/balanced_moe.py) ·
[Measured BF16 comparison](docs/mxfp8_bf16_broad_20261120.md).

Training recomputes routed intermediates by default. To also benchmark saved
activations and a final eligible BF16 cuBLAS weight-gradient trial, pass
`tuning_policy=rtx.AutotunePolicy.preset("quick", allow_saved_moe=True)`.
Set `allow_bf16_dw=False` on that policy to keep both gradients on the MXFP8 path.

Inputs must be contiguous BF16. This remains experimental, not a general
speedup over compiled BF16 MoE. **Known integration limitations:** cold
first-hit tuning under `torch.inference_mode()` fails (use `torch.no_grad()`
to warm the forward cache), and enclosing BF16 autocast currently breaks the
router's FP32 contract even with BF16 input. Run this layer outside autocast
for now. Device-only movement preserves its mixed-precision parameter recipe;
whole-model `.bfloat16()` downcasts router scalars too. See the
[application-side review](docs/balanced_moe_user_review_20261120.md) for tested
checkpoint/cache workflows, startup behavior and exact reproductions.

## Evidence and development

Low-precision implementation error, precision loss versus BF16, model
convergence, and speedup are separate measurements. FP32 references are
numerical oracles, not an all-FP32 training baseline. Optimizer-state precision
is selected by the training application. [Precision policy](PRECISION_POLICY.md).

Documentation examples can be run on a supported GPU:

```bash
python docs/examples/basic_workflows.py --mode all
python -m pytest -q tests/test_documentation.py
```

[Developer guide](docs/development.md) ·
[Benchmarks and decoder training](benchmarks/README.md) ·
[Campaign catalogue](autotune_manifests/README.md).

Pretrained DINOv3 source/checkpoints are optional, separately licensed test
assets and are not shipped. [DINOv3 tests](docs/dinov3_regression.md).
The [SM120 hardware notes](sm120_hardware.md) credit Tri Dao's Quack library.

See [LICENSE](LICENSE) and [CHANGELOG](CHANGELOG.md).
