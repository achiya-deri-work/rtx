# Q/K RMSNorm, RoPE, and learned query scaling

`rtx.qknorm_rope_scale` applies RMSNorm to each token/head, multiplies by a learned channel weight, applies split-half RoPE, and scales each query head by its learned positive gain. It leaves V to the attention caller. The public function and module follow the standalone `flash_attn_prologue` API at `482a819`. The RTX CUDA implementation uses separate fused Triton launches for Q and K so their lengths, strides and head counts can differ.

```python
import rtx

# q, k, v are BF16 [batch, sequence, heads, width]. sin/cos are FP32
# [sequence, width // 2]. Let attention apply its default 1/sqrt(D).
prologue = rtx.RMSNormRoPEScale(
    num_heads=q.shape[2], head_dim=q.shape[3], initial_scale=1.0,
    dense_layout="BSHD", output_format="mxfp8", device=q.device,
)
qm, km = prologue(q, k, sin, cos)
out = rtx.flash_attention(qm, km, v, causal=True)
```

The stable layer entry point is `rtx.RMSNormRoPEScale(num_heads, head_dim, output_format="mxfp8")`. It owns the FP32 master parameters and defaults to first-hit CUDA tuning in both passes. Omit `output_format` for dense output. Pass `device=` to construct the parameters directly on the target device. Use `rtx.qknorm_rope_scale` when the caller owns the affine and log-gain tensors. Both entry points use the same kernels and precision policy.

The prologue supports D=32, 64 and 128. RTX FlashAttention consumes the packed Q and K directly at D=64 or 128 for ordinary softmax with BF16 V. The example uses that native SM120 path. Both packed outputs are instances of `rtx.MXFP8Tensor`. A block-scaled consumer can read the E4M3FN payload from `qm.qdata` and typed E8M0 scales from `qm.scale`. Use the logical tensor and its differentiable `dequantize()` method when gradients need to flow through a dense consumer. For compiled training, put the prologue and that consumer inside the same compiled function. Returning a packed wrapper across an AOTAutograd boundary can cause the compiler to infer an incompatible gradient representation.

## Shapes and parameters

- Packed Q/K use `[T,H,D]`. Dense inputs default to the sibling's `[B,H,S,D]` layout. Pass `dense_layout="BSHD"` for native RTX attention. Q and K may have different head counts.
- RoPE positions are caller-owned, including resets at packed sequence boundaries. Supply `k_sin` and `k_cos` for independent positions or unequal lengths. Packed tables accept `[T,D/2]` or `[T,1,D/2]`. Dense tables accept `[S,D/2]`, `[B,S,D/2]`, or `[B,1,S,D/2]` in either dense activation layout. Singleton batch and token axes may broadcast.
- BF16, FP16 and FP32 activations are supported. The learnable RMSNorm weights `[2,1,D]`, query log-scales `[Hq,1,1]`, and RoPE tables use FP32. Both parameters and both tables support first-order gradients. The module preserves FP32 master parameters through dtype casts.
- The module starts with unit RMSNorm weights and defaults to query gain `1/sqrt(D)` for compatibility. Pass `scale=1.0` to RTX attention when using that initialization. The example uses `initial_scale=1.0` and leaves the conventional factor in attention.

## Layout and compilation

On CUDA the launchers accept strided activations and cotangents directly. Dense layouts keep separate batch and sequence strides through forward and backward. A BHSD input becomes a BSHD view at the kernel boundary, and a shared RoPE table keeps a zero batch stride. Packed inputs keep their THD layout. Position tables contain exactly D/2 frequencies. Outputs have the caller's logical axis order and may have different strides from the input.

With the default Python Inductor backend, forward and backward use scheduler-owned result buffers. Inductor sees the layout views, table broadcasting, packed decode, and the per-head log-gain derivative and can eliminate unused outputs such as inverse RMS during inference. The tuned RMSNorm/RoPE kernels and their schedule-dependent partial reductions run inside RTX launchers. Compile the surrounding model with `torch.compile(model, fullgraph=True)` and warm representative shapes before explicit CUDA graph capture.

## Forward and backward precision

The scalar gain for a query head commutes with its RoPE rotation. The CUDA forward tuner can prepare an effective per-head affine, multiply the gain into inverse RMS, or combine gain and inverse RMS while forming the four RoPE–affine coefficients on chip. The last two forms can process several tokens and heads per thread block. K uses the same choices without a query gain. The learned affine keeps its two independent weights for every channel pair. No per-position coefficient table is written.

Backward chooses its own token and head tile, independently of the selected forward formula. Grouping heads reuses the same RoPE values. For learned RoPE tables, the grouped kernel also sums their per-head contributions inside each block. Q backward applies gain inside the kernel and differentiates the effective affine with a per-head reduction, so both the master affine and the query log-gain receive gradients.

`output_format="dense"` writes the input dtype. `output_format="mxfp8"` quantizes the FP32 rotated result in the forward kernel. Each consecutive group of 32 channels has one power-of-two E8M0 scale, rounded up to fit its maximum finite value into E4M3FN. Upstream gradients travel in the logical activation dtype.

| Training mode | Per-token/head values retained by the prologue | How gradients use them |
|---|---|---|
| Dense | Source and FP32 inverse RMS | Evaluate the RMSNorm and RoPE derivatives at the original input. |
| MXFP8, default `backward_state="output"` | Output payload, scale bytes, FP32 inverse RMS | Decode the actual output, reverse RoPE and affine to estimate the normalized input, and use the decoded output in the RMSNorm projection. |
| MXFP8, `backward_state="residual"` | Output state plus four bits per channel | Correct the decoded value before the inverse and the RMSNorm projection. The forward operand stays MXFP8. |
| MXFP8, `backward_state="input"` | Same packed output and inverse RMS, plus source | Recover the normalized input directly. The RMSNorm projection still uses the packed output. |

See the [eight-seed comparison](qk_residual/README.md) for trained gradients, memory and timing.
At D64 the three MXFP8 modes retain 70, 102 and 198 bytes per token and head respectively with BF16 inputs.
The optional residual requires row scaling and an invertible transform. It uses a separate tuning key.

For MX output-only training, storage for these row values is `D + D/32 + 4` bytes per token/head. Weights, RoPE tables and downstream consumer saves are additional. Inverse backward assumes well-conditioned weights and rotation pairs. Zero weights or an all-zero sine/cosine pair erase information. Use input-saving mode when the model permits zero or very small gains, noninvertible tables, or large gain differences between paired channels. The guard detects exact singularities in eager backward. Relative error in a gradient that sums nearly cancelling terms can be larger than the relative output error.

## Tuning and numerical check

CUDA defaults to RTX first-hit tuning with persistent winners, keyed by device, software, shape, dtype, strides and output mode. The backward search also distinguishes saved state and requested gradients. Use `tuning_policy=rtx.AutotunePolicy.preset("quick", max_trials=2)` to cap trials per context, or `tuning_policy=False` for the fixed schedules. Warm representative forward and backward calls outside CUDA graph capture. CPU uses a PyTorch implementation.

The RTX 5070 Laptop measurements cover 144 packed workloads through 32,768 tokens and 64 heads. The paired training results include both Q and K and the gradients of both learned parameters. [Autotuned forward and backward results](qk_training_autotune_5070/README.md) · [Forward coefficient reuse experiment](qk_rope_fold_5070/README.md)

Run `PYTHONPATH=. python benchmarks/check_qk_prologue_updates.py` to compare a BF16 dense prologue and an MXFP8 output-only prologue against the same unfused FP32 reference. Each arm trains its own affine and query log-scale using AdamW. All arms see the same BF16-representable inputs and FP32 attention/mean-squared-error loss. Results report relative L2 across 12 steps, computed separately for activation gradients and the actual parameter updates. This synthetic comparison isolates prologue error. Model training and convergence require separate evidence.

On the RTX 5070 Laptop with Torch 2.15.0, two sequences of 512 tokens, four heads, and seed 20261204, the command above produced the following relative L2 errors against FP32. Each cell lists BF16 dense / MXFP8 output-only.

| D | Q/K input gradients | Affine AdamW updates | Query log-scale AdamW updates |
|---:|---:|---:|---:|
| 32 | 0.381% / 4.819% | 0.013% / 0.231% | 0.005% / 0.075% |
| 64 | 0.378% / 4.735% | 0.012% / 0.176% | 0.002% / 0.034% |
| 128 | 0.378% / 4.711% | 0.010% / 0.159% | 0.002% / 0.034% |
