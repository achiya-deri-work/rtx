# H128 prepared training recheck

Two HOME RTX 5090s ran the same [E64 AdamW](../../directional/writeback/transfer/finish/README.md) and [E128 Muon](../../directional/writeback/muon/README.md) training protocols on December 25. The [separate scan experiment](../README.md) begins forward with BF16 weights, fits square 16×16 scales and packs both orientations. This recheck measures the previous update publishing both directional 1×16 layouts with delayed outer factors. Input packing still runs in forward.

[Phase times and group ratios](timing.csv) · [E64 GPU 0](e64_gpu0.json) · [E64 GPU 1](e64_gpu1.json) · [E128 GPU 0](e128_gpu0.json) · [E128 GPU 1](e128_gpu1.json)

All 32 forward and backward group ratios cleared 1.35× against the six-product MXFP8 control. The same writer won each E128 screen as before. The update includes clipping, optimizer and next-weight publication for the routed experts with supplied assignments. It excludes the router, shared expert and other layers.

| Experts and tokens | GPU | Forward / MX | Backward / MX | Update / MX | Forward µs, fresh directional → prepared | Update gain over fresh directional |
|---|---:|---:|---:|---:|---:|---:|
| E64 4K | 0 | 1.943× | 1.874× | 1.330× | 144.83 → 96.61 | 4.25% |
| E64 4K | 1 | 1.971× | 1.913× | 1.330× | 138.20 → 94.62 | 4.40% |
| E128 8K | 0 | 2.092× | 2.106× | 1.249× | 166.13 → 92.51 | 6.08% |
| E128 8K | 1 | 2.112× | 2.144× | 1.256× | 160.63 → 91.43 | 6.23% |

Fresh directional packing controls for the 1×16 layout. The change includes scale timing, materialization and scheduling. E128 also had a direct comparison with fresh square packing, which took 159.31 and 156.08 µs against 92.20 and 91.33 µs prepared. These training comparisons use different graph and cache conditions from the scan study. Subtracting times across studies would overstate how precisely we can attribute costs.

Each group contains four observations per arm with six updates per observation. The four groups have four-second gaps. GPU 1 reverses order. A 256 MiB cache sweep precedes each timed update. Speedups use the median of group ratios and times use pooled medians. Both runs checked three changed updates and compared fused publication to a separate writer at matching delayed scales.

## Reproduce on Torch 2.15.0+cu132

Run from the repository root with CuTe DSL 4.9. Each case uses a separate process.

```bash
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH MAX_JOBS=2
for i in 0 1; do
  for e in 64 128; do
    CUDA_VISIBLE_DEVICES=$i python -P -m benchmarks.recheck_situ_prepared "$out" --gpu "$i" --experts "$e"
  done
done
python -P -m benchmarks.recheck_situ_prepared "$out"
python -P -m pytest -q tests/test_situ_pair_peak.py
```
