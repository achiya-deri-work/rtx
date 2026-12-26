# Do optimizer-owned weights help smaller experts?

On both HOME RTX 5090s the original staged AdamW writer made all three forward passes faster, but it only improved complete updates on E64. The E32 backward still misses 1.35×. The [single-CTA finish](finish/README.md) tests whether publishing the next peak more cheaply recovers the E32 regressions.

The table gives medians of four paired group ratios. E32 is D512 with four routes per token. E64 is D1024 with eight routes. All experts have hidden size 128. Forward and backward use all six MXFP8 expert GEMMs as the baseline. The rightmost column compares complete updates to NVFP4 with the same two directional fits but current bank maxima and packing during forward.

| Experts | Tokens | GPU | Forward / MX | Backward / MX | Update / MX | Update / fresh NV |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 4,096 | 0 | 1.450× | 1.007× | 1.020× | 0.974× |
| 32 | 4,096 | 1 | 1.443× | 1.009× | 1.010× | 0.970× |
| 32 | 8,192 | 0 | 1.440× | 1.244× | 1.149× | 0.987× |
| 32 | 8,192 | 1 | 1.434× | 1.264× | 1.136× | 0.986× |
| 64 | 4,096 | 0 | 1.946× | 1.864× | 1.320× | 1.039× |
| 64 | 4,096 | 1 | 1.966× | 1.902× | 1.326× | 1.037× |

On E32 at 8K on GPU 0, forward fell from 76.99 to 67.53 µs while AdamW increased from 123.31 to 136.99 µs. Backward stayed within 0.2 µs. For E64 all eight groups passed both phase thresholds even with the 256 MiB sweep. The smaller banks save less absolute work when the forward pack is removed.

[Protocol](protocol.md) · [Group ratios and percentiles](timing.csv) · [Driver](../../../../../benchmarks/compare_situ_packed_transfer.py) · [Audit](../../../../../benchmarks/report_situ_packed_transfer.py)

## Reproduction

Use the [E128 environment](../README.md). The driver reads registered schedules, checks output and gradients against an FP32 reference, then verifies the separate and staged delayed writers agree exactly on three changing updates. The benchmark covers a routed expert layer with preassigned routes and clipping. It excludes the router, shared experts, per-step host recovery and other layers. The original scorecard charges dynamic packing and remains separate.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_packed_transfer "$out" &
first=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_packed_transfer "$out" --reverse &
second=$!
wait "$first" && wait "$second" || exit 1
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_packed_transfer "$out"
```
