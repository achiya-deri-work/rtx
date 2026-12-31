# RTX Blackwell

**Train and run PyTorch transformers on RTX 50-series GPUs.** RTX includes FlashAttention, fused Q/K normalization and RoPE, MXFP8 and NVFP4 layers, balanced mixture-of-experts routing, and a persistent GPU autotuner. Start with ordinary BF16 tensors and choose where to use lower precision.

[Install](#install) · [RTX 5090 results](#rtx-5090-results) · [Benchmark your GPU](#benchmark-your-gpu) · [Examples](#use-it-in-pytorch) · [Numerical studies](#measurements) · [API reference](docs/api_reference.md) · [Troubleshooting](docs/troubleshooting.md)

## RTX 5090 results

**MXFP8 attention ran 2.25× faster for inference and 1.69× faster for training forward plus backward** across eight shapes against PyTorch BF16 FlashAttention. The inference tuner selected CuTe DSL on all eight. For bidirectional attention with 64-wide heads, inference reached **1.47×** at 4 × 512 tokens, **2.20×** at 4 × 2,048, **2.31×** at 2 × 4,096 and **2.23×** for 16 packed images.

| RTX layer | Shapes | Train forward | Backward | Forward + backward | Inference | Packed-weight inference |
|---|---:|---:|---:|---:|---:|---:|
| MXFP8 linear | 4 | 2.35× | 1.96× | 2.10× | 2.35× | 1.57× |
| NVFP4 linear | 4 | 3.39× | 2.00× | 2.30× | 3.36× | 1.79× |
| MXFP8 SwiGLU | 3 | 2.09× | 1.14× | 1.32× | 2.39× | — |
| NVFP4 SiTU GLU | 3 | 1.66× | 1.28× | 1.37× | 1.84× | — |
| MXFP8 BalancedMoE | 3 | 1.30× | 1.00× | 1.12× | 1.19× | — |
| NVFP4 BalancedMoE | 3 | 1.24× | 1.19× | 1.20× | 1.18× | — |
| MXFP8 attention | 8 | 1.78× | 1.65× | 1.69× | 2.25× | — |

Each cell is the geometric mean of paired BF16 time / RTX time. Higher is faster. We measured warm CUDA graphs on single RTX 5090s with identical inputs and upstream gradients. Forward plus backward has its own timer. Layer timings exclude compilation, tuning and optimizer updates.

- **Linears and MLPs** use compiled PyTorch BF16 controls with the same projections and activations. Inference includes quantization from BF16 inputs. The last column uses explicit weight conversion, which lost to dynamic inference on all eight shapes. A [separate calibrated path](docs/readme_bench/prepacked.md) kept packing for 9 of 14 cases, including six shorter QKV inputs, at **1.06–1.48× dynamic inference**.
- **BalancedMoE** includes routing, top-4 experts, combine and a shared expert. The control uses the same router and compiled BF16 batched GEMMs. NVFP4 applies to the routed forward projections, with MXFP8 in the shared expert. These [MoE measurements](docs/readme_bench/moe_panels.md) use graph-tuned shared experts and allow saved MXFP8 products and BF16 expert outputs. The [example policy](docs/balanced_moe.md) sets a 256 MiB per-layer limit for those two tensors.
- **NVFP4 rows use MXFP8 backward.** The separate [NVFP4 forward and backward encoder study](docs/nvfp4_goal/summary.md) compares against MXFP8 and reports validation at matched time and token counts.
- **Attention** starts with BF16 Q/K/V and includes packing. The eight workloads span bidirectional and causal attention, MHA and GQA, D64 and D128. These measure full sequences and prompt processing.

**[MoE varies by shape](docs/readme_bench/moe_panels.md).** At 4,096 tokens and 32 experts, MXFP8 was near parity for training (1.02×) and slower in backward (0.92×). At 30,720 tokens and 60 experts, MXFP8 reached 1.20× for training and NVFP4 reached 1.29×. At 100 experts, the scalar router logit-scale gradient differed from BF16 by 307% with MXFP8 and 491% with NVFP4 on synthetic inputs. See [numerical differences](docs/readme_bench/moe_panels.md#numerical-differences) before choosing a training precision.

The original study covered 72 searches and 2,160 candidate evaluations. The MoE follow-up used up to 32 trials per component. Attention searched up to 64 training schedules and all 3–5 eligible inference choices per shape. [Original results](docs/readme_bench/results.md) · [Updated MoE results](docs/readme_bench/moe_panels.md) · [Method and reproduction](docs/readme_bench/README.md)

<details>
<summary>Earlier Triton attention comparison against FA2 and FA4</summary>

On an RTX 5090, the Triton implementation of forward-only MXFP8 attention reached **1.47× the faster of FA2 and FA4** by geometric mean across 24 synthetic inputs. It won 22 cases, including the 16-image packed batch at **1.97×**. Both losses were 512-token causal workloads. These are attention timings with packing included. See [frozen model results](docs/attention_inference/README.md) for end-to-end latency and accuracy.

![RTX 5090 forward speed ratios by architecture, sequence length and packing](docs/attention_inference/forward.png)

</details>

### Frozen checkpoints, no training

| Model | Measured batch | Full forward vs FA2 | Full forward vs FA4 | Quality check |
|---|---|---:|---:|---|
| DINOv3 ViT-S/16+ | 4 × 1,024² | **1.176×** | **1.162×** | 0.9972 CLS cosine with two blocks kept in BF16 |
| Ettin Encoder 68M | 2 × 4,096 tokens | **1.142×** | **1.109×** | 4.4856 → 4.4896 masked perplexity with global layers switched |
| TinyLlama 1.1B | 1 × 2,048 tokens | **1.057×** | **1.017×** | 7.7705 → 7.8190 WikiText-2 perplexity |

These are selected RTX 5090 results. Short prompts and small images can favor BF16. [All measured shapes, shorter inputs, cache behavior and quality protocols](docs/attention_inference/README.md#end-to-end-inference-without-training)

## What can I use?

| Workload | PyTorch entry point | Scope |
|---|---|---|
| [FlashAttention](docs/flash_attention.md) | `rtx.flash_attention` | BF16 forward and backward, dense or packed, causal or bidirectional, MHA/GQA, optional zero-value sinks |
| [MXFP8 attention with your projections](docs/flash_attention.md#packed-mxfp8-training-with-your-projections) | `rtx.mxfp8_flash_attention` | Packed BF16 Q/K/V to per-head BF16 output, with square-scaled MXFP8 forward and backward |
| [Sliding-window MXFP8 attention](docs/flash_attention.md#sliding-window-mxfp8-attention) | `window_size=(left, right)` | Packed training, dense or packed inference, and rolling causal KV cache. [RTX 5090 timings](docs/mxfp8_window.md) |
| [MXFP8 attention training](docs/flash_attention.md#projected-mxfp8-training) | `rtx.MXFP8Attention` | Packed BF16 activations in and out. Owns Q/K/V and output projections, optional Q/K RMSNorm, RoPE and query gain, and square-scaled MXFP8 attention |
| [MXFP8 attention inference](docs/attention_inference/README.md) | `inference_precision="mxfp8"` | Opt-in QK and PV quantization on frozen models. BF16 input and output. No retraining |
| [Fused Q/K prologue](docs/qk_prologue.md) | `rtx.RMSNormRoPEScale` | RMSNorm, split-half RoPE and learned gain. Dense or packed MXFP8 Q/K output |
| [MXFP8](docs/mxfp8_linear.md) and [NVFP4](docs/nvfp4_linear.md) projections | `rtx.MXFP8Linear`, `rtx.NVFP4Linear` | Bias-free layers. Both use MXFP8 backward. Dynamic training or prepacked inference |
| [Gated activations](docs/mxfp8_glu.md) and feed-forward blocks | `MXFP8GLU`, `glu_down`, [`MXFP8MLP`](docs/mxfp8_mlp.md), [`NVFP4MLP`](docs/nvfp4_mlp.md) | Experimental. [BF16 or MXFP8 saved activations and training results](docs/saved_glu/README.md). MLPs default to recomputation |
| [Balanced MoE](docs/balanced_moe.md) | `rtx.BalancedMoE`, `rtx.BalancedRouter` | Experimental shared and routed experts, fixed top-k, balanced packed sequences and selectable product, gate/up and expert output storage |
| [Conversion](docs/model_conversion.md) and [PTQ](docs/quantization_policy.md) | `convert_to_mxfp8_training`, `convert_to_nvfp4_training`, `rtx.quantize_` | Select modules, preserve training parameters or pack weights for deployment |
| [Optimizer-owned training weights](docs/packed_training.md) | `rtx.optim.AdamW`, `rtx.optim.Muon` | Experimental on SM120. Prepare packed weights after updates for reuse across forward and backward |
| [Autotuning](docs/first_hit_autotuning.md) | `rtx.AutotunePolicy`, [`rtx.autotune`](rtx/autotune/README.md) | Bounded first-use search for supported layers, persistent winners, offline campaigns and resumable search |

**Hardware.** Native linear kernels target Linux on SM120/SM121. FlashAttention requires SM120. Check the [precision policy](PRECISION_POLICY.md) and [release checklist](docs/release_checklist.md) before deploying this development build.

## Install

From a checkout with Python 3.11+ and an NVIDIA driver compatible with the required CUDA build:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
rtx-autotune probe
```

The distribution is `rtx-blackwell`. Import it as `rtx`. The default stack uses Torch 2.15.0+cu132, TorchAO 0.18.0 and CuTe DSL 4.9.0. For Torch 2.14.1+cu132, substitute `requirements-torch214-cu132.txt` in a fresh environment. [Installation details](docs/installation.md)

## Benchmark your GPU

For the full layer comparison, follow the [tuning and benchmark commands](docs/readme_bench/README.md#reproduce). For a quick attention check, run this from the checkout root on an idle SM120 GPU.

```bash
python -m benchmarks.bench_attention
```

The six-case smoke benchmark compares PyTorch FlashAttention, RTX BF16 and RTX MXFP8 on identical BF16 inputs. It checks numerical error, warms the kernels and times CUDA graph replays including input packing. Higher ratios favor MXFP8. No model downloads or external FlashAttention install are needed. For a wider sweep, add `--suite broad --output forward.json`. [Workloads, measurement protocol and optional upstream FA4 comparison](docs/attention_inference/README.md)

## Use it in PyTorch

Already using PyTorch SDPA or `varlen_attn`? [Register RTX as a FlashAttention provider](docs/flash_attention.md#use-pytorch-sdpa-and-varlen_attn) to keep your model's attention calls and layouts. Choose `RTX` for BF16, `RTX_MXFP8` for automatic MXFP8 backend selection or `RTX_MXFP8_CUTE` for CuTe DSL. Both MXFP8 providers require `torch.inference_mode()` for quantization.

### Apply attention to a frozen model

Pass Q, K and V after the model's existing projections and positional encoding. Dense tensors use `[batch, sequence, heads, head_dim]`. For packed batches, see [the variable-length example](docs/flash_attention.md).

```python
import torch
import rtx

q, k, v = torch.randn(3, 4, 2048, 8, 64, device="cuda", dtype=torch.bfloat16)
with torch.inference_mode():
    y = rtx.flash_attention(q, k, v, causal=False, inference_precision="mxfp8")
```

Omit `inference_precision` for BF16 attention with autograd. For language models, set `causal=True` on the prompt. Use BF16 for one-token decode. The fused Q/K prologue is optional and changes model semantics if the original model has no Q/K normalization.

### Train a low-precision projection

```python
import torch
import rtx

layer = rtx.MXFP8Linear(768, 3072, device="cuda", autotune="quick")
x = torch.randn(2048, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
project = torch.compile(layer, fullgraph=True, dynamic=False)
project(x).float().square().mean().backward()
```

`NVFP4Linear` uses NVFP4 forward and MXFP8 backward. Both frontends replace bias-free BF16 projections. The training conversion helpers preserve parameter identity. For serving, `layer.eval().to_quantized_weight()` packs the weights. Keep the BF16 checkpoint for training. [Inference and checkpoint guide](docs/inference.md)

### Choose a tuning budget

Linear layers look for a cached winner on first use. A miss under the default balanced policy admits up to 16 trials with a soft 30-second search budget. Use `"quick"` for eight trials, `"cache"` to reuse existing results without searching, or `"off"` to use portable settings. Compilation can still happen on first use. Warm the shapes you need before CUDA graph capture.

GLU and MLP tuning is opt-in. MoE has its own search policy. Attention defaults to shape-based schedules and supports [optional calibration on representative packs](docs/attention_autotuning/plans.md). [Budgets and cache compatibility](docs/autotune_effort.md) · [Runtime resources](docs/execution_resources.md) · [Offline tuning](docs/autotuning.md)

## Measurements

| Question | Evidence |
|---|---|
| How fast is attention on a frozen model? | [Forward-only benchmarks and pretrained model quality](docs/attention_inference/README.md) |
| How fast was projected MXFP8 training in the original comparison? | [1.282× the faster of FA2 and FA4](docs/fa4_5090_survey/mx_followup/panels/README.md) across 22 synthetic packed workloads by geometric mean on RTX 5090. Includes backward. Excludes input projection, the rest of the model and optimizer |
| Does training with MXFP8 change loss? | [152M-parameter FineWeb-Edu study](docs/byte_attention/fineweb/README.md). After 1.007B input positions, the causal pair scored 1.17143 BF16 and 1.17190 MXFP8 bits per target on fresh text |
| Do other architectures behave similarly? | [TinyStories masked encoders and causal MHA/GQA decoders](docs/byte_attention/long/README.md) across two seeds and two model sizes |
| What happens if I change precision after training? | [TinyLlama 1.1B](docs/tinyllama_attention/README.md) with frozen weights, including cached decoding and a Q/K ablation |
| Where do the linear, MLP and MoE paths win or lose? | [Workload-level BF16 comparisons](docs/mxfp8_bf16_broad_20261120.md) |
| How does experimental NVFP4 training compare with MXFP8? | [Bidirectional encoder results and limitations](docs/nvfp4_goal/summary.md) for SiTU and attention projections with NVFP4 forward and backward. Includes startup costs and validation at equal time and equal data. |

Projected MXFP8 training is an explicit opt-in. Its square scales and backward arithmetic differ from the row-scaled Q/K path. [Choose the attention contract](docs/flash_attention.md#projected-mxfp8-training).

## Limits and development

- The optional packed-down MLP schedule has a [known fault on the all-one shape](docs/mxfp8_mlp_numerics.md). Use the conservative default.
- For [BalancedMoE](examples/balanced_moe.py), warm cold tuning under `torch.no_grad()` outside autocast. Preserve FP32 router scalars when moving devices. See [integration limits](docs/balanced_moe_user_review_20261120.md).
- [Run examples](docs/examples/basic_workflows.py) · [Developer guide](docs/development.md) · [Benchmark guide](benchmarks/README.md) · [Documentation index](docs/README.md) · [Changelog](CHANGELOG.md)

[Apache-2.0](LICENSE) with [BSD-3-Clause vendored FA4](rtx/_fa4/UPSTREAM.md). Pretrained weights, DINOv3 source and evaluation datasets are separately licensed and excluded from the package. [SM120 notes and credits](sm120_hardware.md)
