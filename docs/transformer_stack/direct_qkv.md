# Direct dV stores and projection checkpointing

18 December 2026 · RTX 5090 · Torch 2.14.1+cu132 · SM120

The four-layer mixed-image encoder used **468.5 MiB peak** with combined
QKV and input normalization checkpointing, down from **533.0 MiB** with
the default separate projections. Forward plus backward took 8.131 ms
versus 8.197 ms. The 0.8% timing difference is small. The practical gain
on this workload is the 64.5 MiB reduction in peak allocation.

## How to use it

Pass the residual and its normalizer together. The module keeps the
caller's parameters and checkpoint keys intact. The input norm is distinct
from the Q/K RMSNorm performed after projection.

```python
norm = torch.nn.LayerNorm(512, device="cuda", dtype=torch.bfloat16)
attn = rtx.MXFP8SelfAttention(
    512, device="cuda",
    config=rtx.MXFP8AttentionConfig(qkv_projection="combined"),
)
y = x + attn(x, checkpoint_norm=norm, sin=sin, cos=cos,
             cu_seqlens=offsets, max_seqlen=bound)
```

Both projection layouts support `checkpoint_norm`. Use the same argument
for [autotuning](../attention_autotuning/plans.md). Omit it for pre-normalized
inputs. The module accepts LayerNorm or RMSNorm over the embedding dimension.
The timing study uses BF16 LayerNorm. FP32 RMSNorm weights with BF16 inputs
can trigger PyTorch's unfused implementation.

## What changed

Previously, combined backward produced dV in a standalone BF16 tensor.
The paired Q/K backward kernel copied it into the projection gradient.
In the new [combined operator](../../rtx/_qk_mxfp8_encoder.py) a single
allocation stays private until all three slices have been filled.
[MHA stores](../../rtx/kernels/qk_mxfp8_packed.py) write their final dV
values directly. GQA writes them from the KV reduction after FP32
accumulation, including the separate-partial plan. The Q/K prologue fills
the remaining slices. Each backward owns its buffer. This removes the
extra read and write of 16 MiB each per layer on the mixed MHA64 workload.

The [original trace](attention.md) spent 0.230 ms across four paired
prologue backward launches. The new trace recorded 0.162 ms. The grid
changed from three groups to two. There was no replacement copy kernel.
The full stack still had 182 launches. These are separate Nsight Systems
observations and include instrumentation effects.

The non-reentrant checkpoint includes input normalization and projection
together. Checkpointing just the norm would let the linear save the entire
normalized input for weight gradients. Attention and its saved packed
operands stay outside the checkpoint. Inference skips checkpointing.

## Paired training measurements

Each arm used the same synthetic input, weights, upstream gradient and
MLP policy. Each row compares medians of 16 CUDA graph replays per arm.
Group order was ABBABAAB, BAABABBA, BAABABBA, ABBABAAB, separated by
four seconds. Speedup is the reciprocal of the median group B/A ratio.
Clocks were uncontrolled. A change under 2% should be treated cautiously.

| Four-layer mixed-image MHA64 stack | A ms | B ms | Speedup | Evidence key |
|---|---:|---:|---:|---|
| Previous combined with copy → direct combined | 8.230 | 8.100 | 1.016× | copy |
| Separate → direct combined | 8.179 | 8.113 | 1.009× | direct |
| Direct combined → same with checkpoint | 8.133 | 8.141 | 1.000× | normpair |
| Separate → same with checkpoint | 8.204 | 8.197 | 1.002× | sepcheck |
| Separate → direct combined with checkpoint | 8.197 | 8.131 | 1.008× | joint |

The last pair exercises the public module API. The copy control used an
isolated snapshot of the previous prologue. The other first four pairs
used explicit internal plans. All used fullgraph Inductor with four
residual blocks and the [tuned recompute MLP](saved_mlp.md). Allocation
figures are deltas above the warmed model and input allocations.

| Layout | Live after forward | Peak | Evidence key |
|---|---:|---:|---|
| Separate | 428.0 MiB | 533.0 MiB | joint |
| Direct combined | 435.5 MiB | 540.5 MiB | normpair |
| Separate with checkpoint | 363.5 MiB | 468.5 MiB | sepmem |
| Direct combined with checkpoint | 363.5 MiB | 468.5 MiB | jointmem |

The following isolated attention layers include Q/K normalization,
split-half RoPE, query gain, all projections, dX and parameter gradients.
They compare separate projections with direct combined QKV on eager CUDA
graphs, with input normalization outside the measured region.

| Workload | Separate ms | Combined ms | Speedup |
|---|---:|---:|---:|
| Mixed 16 images MHA64 | 1.214 | 1.185 | 1.023× |
| Mixed 16 images MHA128 | 3.349 | 3.186 | 1.050× |
| Packed causal text GQA128 | 2.620 | 2.483 | 1.055× |
| 16 × 256 MHA64 | 0.234 | 0.216 | 1.084× |

Every listed paired forward matched exactly. The highest isolated-layer
gradient relative L2 was 0.409%. The public four-layer comparison reached
4.48% on one gradient. The BF16 dX reduction order changes between layouts,
and subsequent MXFP8 layers can amplify small changes. The stack screen
also checked 12 replay pairs per case against within-arm variation.
The [151M training run](convergence.md) predates these changes. This study measures
execution and gradient agreement only.

## Reproduce

[Raw observations, allocation checks, timeline and source hashes](direct_qkv.json.gz)
include the earlier copy comparison for historical reference. Extract the
[recompute schedule](saved_mlp.md) and run each command in a fresh process.

```bash
python -m benchmarks.profile_transformer_stack --pack images --save recompute \
  --mlp-config saved-mlp-schedules/recompute.json --compare checkpoint \
  --candidate-plan combined_qkv --output joint.json
python -m benchmarks.profile_transformer_stack --pack images --save recompute \
  --mlp-config saved-mlp-schedules/recompute.json --attention-plan combined_qkv \
  --checkpoint-projection --output jointmem.json
python -m benchmarks.profile_transformer_stack --pack images --attention-only \
  --compare attention --candidate-plan combined_qkv --output images64.json
python -m pytest -q tests/test_attention_projection_plans.py
```
