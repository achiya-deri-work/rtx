# Testing the second quantization in SiTU backward

Use the [gradient study](../protocol.md) settings, the same RTX 5090 per optimizer, seeds 741–743, the archived D512 schedule and the same masked bytes. Keep BF16 attention, RMS prenorm, QK RMSNorm, FP32 rotary tables, NVFP4 projections and both optimizer recipes. The model has six blocks, 1,280 SiTU channels, and 8,192 positions per update. The forward computation never changes. No MXFP8 GEMMs enter the new training paths.

## Source choices

For backward, the usual kernel decodes a saved NVFP4 operand, applies a signed 16-point Hadamard transform along the new reduction axis and fits NVFP4 with a choice of maxima mapped to 4 or 6. It also rounds the gradient scales in separate CTAs. The study changes the input to the transform. Gradient quantization, signs, the outer scale, the downstream GEMMs and the RNG draw order stay fixed.

| Key | How the backward operands are formed |
|---|---|
| nn | Decode the forward copies for every operand. |
| x | Use the saved BF16 layer input divided by the original row equalizer for gate/up dW. |
| w | Read the original BF16 gate/up and down weights. The down weight affects the hidden derivative and therefore gate/up dW. Both sets of weights affect dX. |
| wx | Use both changes together. |

Down dW always uses the packed SiTU activation. A different incoming gradient can still change that derivative in earlier blocks. At fixed incoming gradient it must be identical. The BF16 inputs are references to the original tensors. Keeping the input live can extend its lifetime. For 8,192 × 512, a BF16 input uses 8 MiB versus 2.25 MiB of FP4 and scales. The net peak depends on what else keeps the input live.

The [CuTe DSL study](../../../../../../benchmarks/dense_partner_source.py) uses a 128-thread CTA per 64 × 32 source tile, logical row-major contiguous BF16, and a 32-byte aligned vector load per thread. The same 8 KiB of shared memory per CTA stages the transpose. Each lane reads one group of 16 along the transposed axis and writes its packed E2M1 bytes and MMA-layout scale. The compiled launcher uses TVM FFI and optimization level 3. The benchmark patches the dense partner call inside its process. No public schedules or model defaults change.

## Checks

[Training](../../../../../../benchmarks/masked_partner_source.py) verifies initialization, data, evaluation windows, initial predictions, final random state and finite optimizer state. Each control checks 105 updates and two validations against its archive. Each alternative trains independently for 1,500 updates. Loss differences use the matching full control from the archive. The additional evaluation window has 157,696 masked targets. The late average uses the original 19,712 targets at updates 1,221, 1,314, 1,407 and 1,500.

[Replay](../../../../../../benchmarks/trace_partner_source.py) advances the original NVFP4 trajectory through every update and verifies its complete history. At the same 25 steps as the [earlier trace](../trace/protocol.md), each variant starts with the same optimizer state and weights. All variants must match incoming loss and accuracy, the control random stream and the final block's down dW. Switching X alone must preserve all other raw gradients in the seven hidden matrices and the tied embedding. The [report](../../../../../../benchmarks/report_partner_source.py) checks the original control statistics against the earlier trace exactly. For each update it pools squared norms before division. Late figures are medians over 33 paired observations from steps 384–1,500. These observations are correlated within seeds.

## Reproduce

Use the [HOME environment](../../../../masked_e128/protocol.md) with the original shard and a fresh output directory.

```bash
export out="$(mktemp -d)"
for job in masked_partner_source trace_partner_source
do
    CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.$job adamw "$out" &
    first=$!
    CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.$job muon "$out" &
    second=$!
    wait "$first" && wait "$second" || exit 1
done
python -P -m benchmarks.report_partner_source --root "$out"
CUDA_VISIBLE_DEVICES=0 python -P -m pytest -q tests/test_dense_partner_source.py
```
