# RMSNorm with optimizer-owned packed projections

`rtx.optim.RMSNormLinear` wraps a projection and initializes an FP32 RMSNorm
gain. The gain stays FP32 when the model is moved or cast. Before optimizer
binding, the wrapper applies FP32 RMSNorm and calls its child projection at the
original input dtype. Binding the child with an RTX optimizer enables the fused
packed training path.

```python
import torch
import rtx
from rtx.optim import AdamW, RMSNormLinear

projection = rtx.MXFP8Linear(512, 1536, device="cuda", dtype=torch.bfloat16)
layer = RMSNormLinear(projection, eps=1e-5)
optimizer = AdamW(layer, weight_storage="mxfp8", autotune="quick")

x = torch.randn(2048, 512, device="cuda", dtype=torch.bfloat16)
loss = layer(x).float().square().mean()
loss.backward()
optimizer.step()
```

Choose `weight_storage="nvfp4"` for the optimizer's direct NVFP4 policy. MXFP8
and direct NVFP4 support ragged token counts. The direct path zero-pads to a
128-row panel internally, trims before attention and zero-extends the upstream
gradient for the adjoint. Both modes use the optimizer's existing 128-wide matrix
alignment. Input must be contiguous BF16 on the projection device. The result
is BF16 with the input's leading dimensions and the projection's output width.

For an existing optimizer-owned projection, call
`rtx.optim.rmsnorm_linear(x, projection, norm.weight, norm.eps)` with a
contiguous FP32 gain and a positive finite epsilon. For joint self-attention, passing the bound attention module returns
the concatenated QKV projection before QK normalization and RoPE. For
example, use `qkv = rtx.optim.rmsnorm_linear(x, attn, norm.weight, norm.eps)`.
The function also accepts the optimizer's packed QKV or KV stack. Its optional `start` and `count`
arguments select a contiguous range of logical projections. Each logical
weight still receives its own gradient and optimizer update.

## Arithmetic and saved state

The packer computes the row inverse RMS and gain multiplication in FP32.
It writes feature-axis blocks for the projection and, when the weight
requires a gradient, token-axis blocks for the weight gradient. Each
orientation fits scales on its own original FP32 values. MXFP8 uses E4M3 with
round-up E8M0 scales. Direct NVFP4 uses its fixed outer activation factor and
selects between the two block scales from the 4/6 fit. The direct NVFP4
gradient products retain the optimizer's existing stochastic rounding policy.

Autograd holds aliases to the residual input and gain, one FP32 inverse RMS
per row, and the packed operands used by backward. The normalized activation
has no dense BF16 allocation. Given the BF16 gradient from the low-precision
projection adjoint, the normalization adjoint computes its reductions and
pointwise operations in FP32. The gradient returned to the residual stream
is BF16 and the gain gradient is FP32. A zero gain is valid and still receives
a gradient. This is a first-order training operator.

For each row let `r = rsqrt(mean(x²) + eps)`, `z = x * r`, and
`u = upstream * gain`. Then `dx = r * (u - z * mean(u * z))` and
`dgain = sum_rows(upstream * z)`. This uses the original residual, with
no division by the gain and no reconstruction from quantized values.
Keep the residual unchanged until backward.

## Scheduling and capture

With the default `autotune=None`, the optimizer searches both activation
packing and the projection schedules. The projection search times training
forward and backward separately, checks output and gradients against the
seed under identical RNG, and records its choices in the `prenorm` entry
of `opt.tuning_results`. MXFP8 dW currently uses an unsplit packed product.
An explicit effort on the wrapper or function overrides packing effort and
uses the default projection schedule.

The Triton packing schedules
vary tile shape, warp count, and how rows are assigned for the inverse RMS.
For widths up to 512 in NVFP4 or 1024 in MXFP8, candidates can compute the
inverse RMS and write both packed layouts in one launch. The two-launch
schedule computes only inverse RMS in its first launch. The second launch
reads the residual and inverse RMS, applies the FP32 gain, and emits both
layouts. The weight GEMMs consume the emitted layouts directly.

Tuning validates packed bytes and inverse RMS against the control, then times
16 operations per CUDA Graph replay. The winner is stored in the optimizer
cache's `optimizer/prenorm` directory. Warm the relevant shape and gradient
paths before explicit capture. Capture reuses the in-memory winner. The
`"off"` mode uses the two-launch control and the `"cache"` mode can restore
existing results without timing candidates.

On one RTX 5090 with PyTorch 2.15.0+cu132 and Triton 3.9, the following
median timings were recorded for the packing operation. Each median used
seven samples of five 16-operation graph replays.

| Format | Tokens | Width | Two-launch control | Selected | Selected launches |
| --- | ---: | ---: | ---: | ---: | ---: |
| MXFP8 | 128 | 128 | 2.30 µs | 1.79 µs | 1 |
| NVFP4 | 128 | 128 | 2.94 µs | 2.04 µs | 1 |
| MXFP8 | 2,048 | 512 | 4.35 µs | 4.09 µs | 1 |
| NVFP4 | 2,048 | 512 | 5.24 µs | 4.48 µs | 2 |
| MXFP8 | 8,192 | 384 | 10.01 µs | 6.65 µs | 1 |
| NVFP4 | 8,192 | 384 | 11.27 µs | 8.60 µs | 2 |
| MXFP8 | 8,192 | 1,536 | 23.55 µs | 23.15 µs | 2 |
| NVFP4 | 8,192 | 1,536 | 28.32 µs | 27.14 µs | 2 |

The focused tests compared both packed orientations and normalization
gradients against independent FP32 references, exercised an optimizer update,
and checked eager training, fullgraph compilation, CUDA Graph replay with
changed inputs, and separated QKV gradient edges.
