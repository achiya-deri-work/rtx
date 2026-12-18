# Attention output with four correction bits

For the native projection without extra correction bits, see the
[training comparison](native_output.md).

On an RTX 5090, storing the pre-projection attention result O in corrected
MXFP8 saved **15 MiB peak across four packed encoder blocks**. A forward
and backward step took **9.114 ms versus 7.989 ms** with BF16 O. Choose
this option for memory pressure. BF16 remains the default.

```python
attn = rtx.MXFP8SelfAttention(
    512, device="cuda",
    config=rtx.MXFP8AttentionConfig(
        output_storage="mxfp8_residual", qkv_projection="combined",
    ),
)
# x is the residual stream before the caller's input LayerNorm.
y = attn(x, checkpoint_norm=norm, residual=x, sin=sin, cos=cos,
         cu_seqlens=offsets, max_seqlen=bound)
```

The skip tensor is optional. Passing it adds the skip in FP32 before the
final BF16 store. The returned tensor already includes that addition.
The storage policy works with both QKV layouts, either mask, 8 or 2 KV
heads and head dimensions 64 or 128. It is independent of saved Q/K state.
The autotuner compares plans within the chosen policy. It never chooses
whether to compress O.

## Representation and consumers

The [attention epilogue](../../rtx/kernels/qk_mxfp8_packed.py) rounds O to
BF16 in registers. Each group of 32 features in one token and head uses
32 E4M3 bytes, one E8M0 byte and 16 correction bytes. This is 49 bytes
instead of 64. Adjacent channels share a byte, even channel first in the
low nibble. No global BF16 copy of O is needed.

The [codec](../../rtx/kernels/qk_mxfp8_output.py) indexes magnitudes on an
E4M7 grid. It rounds to the nearest E4M3 magnitude with midpoint ties up.
The correction is the signed distance in grid steps, biased by eight.
Applying it to the index handles exponent transitions without losing a bit
at the lower edge of a binade. Normal scaled BF16 values are representable
exactly. Below the minimum normal E4M3 magnitude the step is 2⁻¹³ in scaled
units, so small values can still round to zero. This differs from the
[earlier floating-point simulation](README.md#local-precision-experiment).

Both projection forward and dW decode tiles to BF16, use BF16 tensor-core
products, accumulate in FP32 and return BF16. The dW kernel reduces over
tokens without a split-K scratch allocation. This limits parallelism on
narrow matrices. The [dO producer](../../rtx/kernels/qk_mxfp8_projection.py)
uses the same decoder for the FP32 sum of O times decoded square-scaled dO.
The existing FP32 dQ accumulation and the combined dV store are unchanged.

## Matched training steps

18 December 2026, SM120, Torch 2.14.1+cu132. Each pair used the same BF16
inputs, upstream gradients and weights, combined QKV and 16,384 packed
tokens. CUDA graph order was ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with
four seconds between groups. Times are medians of 16 observations per arm.
The largest gradient error is the maximum relative L2 among dX and all
parameter gradients in the initial comparison.

| Workload | BF16 O | Corrected O | Output error | Largest gradient error |
|---|---:|---:|---:|---:|
| Mixed images, bidirectional MHA64, attention only | 1.236 ms | 1.464 ms | 0.00245% | 0.264% |
| Text, causal GQA128, attention only | 2.586 ms | 2.959 ms | 0.00272% | 0.349% |
| Mixed images, four MHA64 blocks, explicit skip | 7.989 ms | 9.114 ms | 0.156% | 4.26% |

The two isolated attention comparisons used eager graph capture without a
skip. The stack used fullgraph Inductor, input norm checkpointing and the
[tuned recomputation MLP](saved_mlp.md). Live allocation after forward fell
from 363.5 to 348.5 MiB and peak allocation from 468.5 to 453.5 MiB above
the warmed model and inputs. Over 12 additional paired replays the largest
between-arm error was 4.51%. Within-arm maxima were 2.59% and 2.94%.
These synthetic steps do not establish training convergence.

**Use the explicit skip for a matched comparison.** In a separate diagnostic
with the addition outside the module, Inductor fused three BF16 projections
into addmm while the corrected path rounded before the external addition.
Output error reached 0.731% and the final layer's query log-gain gradient
differed by 15.14%, failing the 10% gradient screen. This comparison changes
projection arithmetic as well as storage. The explicit skip uses the same
FP32 projection and addition order on both sides. It does not change global
PyTorch reduction settings.

[Measurements](output.json.gz) include the failed comparison, replay
controls, per-tensor errors and raw timing samples. The diagnostic was
measured during development before the explicit skip was finalized. The matched stack used the final skip implementation.

## Reproduce

Extract the [recompute schedule](saved_mlp.md#reproduce) and run each
comparison in a fresh process. Omit `--fuse-residual` on the last command
for the external-add diagnostic. The profiler writes the results before
raising on a failed replay screen.

```bash
python -m benchmarks.profile_transformer_stack --compare output --attention-only \
  --attention-plan combined_qkv --pack images --output images.json
python -m benchmarks.profile_transformer_stack --compare output --attention-only \
  --attention-plan combined_qkv --pack text --d 128 --kv 2 --causal --output text.json
python -m benchmarks.profile_transformer_stack --compare output --pack images \
  --attention-plan combined_qkv --save recompute --checkpoint-projection \
  --mlp-config saved-mlp-schedules/recompute.json --fuse-residual --output stack.json
python -m pytest -q tests/test_qk_mxfp8_output.py
```
