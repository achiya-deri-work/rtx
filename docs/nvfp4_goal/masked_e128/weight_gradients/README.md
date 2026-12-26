# E128 output and value weight gradients

[Paired losses and accuracies](index.html) · [Seed differences](summary.csv) · [Single-update replay](../gradients/README.md)

The 18 bidirectional training runs changed only the computation of the O or V weight gradient, or both, to MXFP8. They used the same initial parameters, data, optimizer settings and 1,500 updates as the archived controls for seeds 741–743. The table averages native loss over seeds on the larger validation window of 630,784 targets.

| Optimizer | MXFP8 control | NVFP4 control | O dW | V dW | Both |
|---|---:|---:|---:|---:|---:|
| AdamW | 0.29431 | 0.29597 | 0.29651 | 0.29912 | 0.29549 |
| Muon with AdamW | 0.27222 | 0.28057 | 0.27969 | 0.28004 | 0.27864 |

Changing both gradients lowered loss against NVFP4 on two Muon seeds and one AdamW seed. The Muon mean recovered 23% of the gap, with a paired standard deviation of 0.00323 against a mean improvement of 0.00194. Keep the existing recipe. These diagnostic runs make no throughput claim.

Run from the repository root in the pinned environment.

```bash
out=$(mktemp -d)
for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$i python -P -m benchmarks.train_e128_vo "$i" "$out"
done
python -P -m benchmarks.report_e128_vo_training "$out" --out "$out"
```
