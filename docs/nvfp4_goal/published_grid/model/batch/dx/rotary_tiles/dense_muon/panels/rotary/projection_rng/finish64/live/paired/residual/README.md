# Residual rounding in compiled MXFP8 validation

[Parent comparison](../README.md) · [Original screen](protocol.md) · [Results by training format and optimizer](results.csv)

With gradients off, enforcing the BF16 value of the sum after **both** attention and expert residual additions restored the original batch loss and accuracy in all 192 checks. This is a result for compiled Torch 2.15 on the HOME E128 model. It verifies two scalar metrics per batch. Logits and gradients were not compared.

The original probe exposed the embedding, selected residuals, or both as extra outputs. None restored the reference loss in any of the 96 batches on AdamW MXFP8 and Muon NVFP4. In the generated code, the gradient-enabled forward rounds the first attention residual to BF16 before the FP32 RMSNorm reduction. The no-grad graph can use the unrounded result in the reduction even when it also writes a BF16 output.

The follow-up applied a precision boundary to the same residuals. Both training formats on both optimizers ran through updates 100, 200 and 300 of seed 711. Each score used the same MXFP8 validation with 16 batches and the same live weights as the gradient-enabled reference. All saved training histories and reference means matched their originals.

| No-grad variant | Changed loss / 192 | Changed accuracy / 192 | Max incremental MiB |
|---|---:|---:|---:|
| Unmodified | 192 | 187 | 820 |
| Round-trip dtype view | 192 | 187 | 820 |
| Force all precision casts | 192 | 190 | 820 |
| Round attention residuals only | 192 | 189 | 868 |
| Round expert residuals only | 192 | 188 | 820 |
| Force BF16 through sign bit and negation | 0 | 0 | 820 |
| Explicit finite-value rounding after both additions | 0 | 0 | 724 |
| Gradient-enabled reference | 0 | 0 | 4,360 |

The sign operation flips the sign bit of a BF16 value and then negates it to restore the original sign. The other probe implements round-to-nearest-even with integer operations on finite FP32 bit patterns. Both are diagnostics for the compiler behavior. The CPU test checks all finite BF16 inputs, including signed zeros. Neither has a production dispatch path. These probes ran in fixed order with three measurements per case and include stalls up to 1.22 seconds. Use the [interleaved comparison](../README.md) for throughput.

## Reproduction

Use the [parent environment](../README.md) with a fresh directory. The original screen covers two pairings and the rounding study covers all four.

```sh
mkdir -p "$out"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_readout adamw mx --out "$out"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_situ_readout muon nv --out "$out"
for key in mx nv; do
  CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_rounding adamw "$key" --out "$out"
  CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_situ_rounding muon "$key" --out "$out"
done
python -m benchmarks.report_situ_readout --out "$out"
python -m pytest -q tests/test_situ_live_loop.py
```
