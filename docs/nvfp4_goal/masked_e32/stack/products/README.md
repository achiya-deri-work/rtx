# E32 shared SiTU backward at 8K

Parallel down and gate/up products with **64 × 128 tiles for both weight gradients** improved the full update by 1.07–1.12% with AdamW and 0.75–0.88% with Muon. This schedule won all 16 paired groups against the previous NVFP4 control. E32 remains below 1.25×. The pooled wall medians leave 0.45 ms per update to save on AdamW and 0.84–0.86 ms on Muon.

| Full update | Previous / MXFP8 | Overlap / MXFP8 | New backward ms |
|---|---:|---:|---:|
| [AdamW screen](eproducts0.json) | 1.16947× | 1.18205× | 3.993 |
| [AdamW reversed](econfirm0.json) | 1.16937× | 1.18260× | 3.991 |
| [Muon screen](eproducts1.json) | 1.13441× | 1.14309× | 3.885 |
| [Muon reversed](econfirm1.json) | 1.13358× | 1.14383× | 3.873 |

The [screen](updates.csv) kept the [same router](../bins/README.md), full MXFP8 baseline, routed experts, optimizer settings and random draws. Each of six bidirectional blocks has QK RMSNorm, BF16 attention, four active H128 experts of 32, and a shared H512 SiTU. The 16 × 512 batch uses per-sample Sinkhorn and pooled quota and repair. Each order used seed 741, 12 warmup updates and four groups of four windows of 32 updates per arm. Gaps were four seconds. Both precisions matched their own archived 524 training readings and five validation checks. Every NVFP4 variant matched the NVFP4 control's RNG and optimizer states at the checks. This is one seed.

The down-only variant forks down dW. Both forks with 64 × 64 dW tiles are labeled both. Half switches both tiles to 64 × 128. Wide uses 64 × 128 down and 128 × 128 gate/up. Full uses 128 × 128 for both. All parallel variants launch weight gradients first. Unlike [H1280](../../../masked_dense/refresh/overlap/README.md), H512 has only 64 gate/up dW blocks at 64 × 128. Widening the output tile halves this to 32 and lost on both boards. The smaller configuration leaves enough SMs for concurrent dX. This explanation is consistent with grid sizes. Only H1280 has a direct overlap trace.

## Reproduce

Use the [same environment and data](../../per_sample/protocol.md) as the archived E32 run.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
root=$(mktemp -d)
b="$root/products"
mkdir "$b"
ln -s "$PWD/docs/nvfp4_goal/masked_e32/stack/bins" "$root/bins"
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES=$i
    python -P -m benchmarks.transfer_situ_products "$i" "$b/eproducts$i.json"
    python -P -m benchmarks.transfer_situ_products "$i" "$b/econfirm$i.json" --confirm --reverse
done
python -P -m benchmarks.report_shared_products "$b"
```
