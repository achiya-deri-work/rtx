# D512 masked training at 8,192 tokens

Keeping exact zero gradients on the fast reciprocal path improved full-update throughput by **0.56–0.73%** over [paired stores](../situ_panels/README.md). The combined change won all 16 timing groups on two RTX 5090s. D512 Muon still needs 96–114 µs per update to reach 1.25× MXFP8. Keep these options experimental.

| Optimizer and order | Previous NVFP4 / MXFP8 | New NVFP4 / MXFP8 | NVFP4 backward ms, previous → new | New vs previous |
|---|---:|---:|---:|---:|
| AdamW [first](zreg0.json) | 1.30985× | 1.31974× | 3.163 → 3.123 | +0.73% |
| AdamW [reversed](zconfirm0.json) | 1.31060× | 1.31893× | 3.160 → 3.123 | +0.64% |
| Muon [first](zreg1.json) | 1.22159× | 1.22832× | 3.065 → 3.017 | +0.56% |
| Muon [reversed](zconfirm1.json) | 1.22491× | 1.23209× | 3.058 → 3.014 | +0.61% |

[All timings and peak allocations](updates.csv) use the same six-block bidirectional model, 16 × 512 masked-byte data, QK RMSNorm, FP32 RoPE and BF16 attention. Each arm ran 12 warmup steps then 16 windows of 32 updates in four interleaved groups with four-second gaps. Ratios use matched wall-time groups including clipping, optimizer and metric readback. Phase times use 16 event samples. All runs used seed 741. Timing groups share a training trajectory.

The 524 loss, accuracy and gradient norm readings matched each precision's own archive. NVFP4 validation, RNG and optimizer checks matched the previous NVFP4 path at steps 12, 140, 268, 396 and 524. The existing loss difference between MXFP8 and NVFP4 remains. The [three-seed qualification](../pack_grid/README.md) for AdamW applies to the earlier one-grid schedule.

## Why it helped

The MS-EDEN reciprocal guard sent exact zeros through the fallback division for tiny values. The new guard distinguishes both signs of zero from tiny nonzero gradients. The latter and extreme divisors retain their slow path. The SiTU derivative also uses the [corrected FP32 arithmetic](../../../fma_panels/README.md) previously tested on experts. There is no runtime scan for zero density.

[Graph node timings](nodes.csv) are means over updates 13–24 in the [Muon trace](ztrace1.json). The last block accounted for the savings. The earlier five blocks together became slightly slower. The trace measures elapsed time and does not count branches.

| Last block kernel | Previous µs | New µs |
|---|---:|---:|
| SiTU derivative | 68.3 | 50.8 |
| SiTU gradient packing | 13.7 | 7.9 |
| QKV gradient packing | 22.0 | 13.6 |
| O gradient packing | 13.0 | 5.5 |

The diagnostic runs use `zero` for the derivative guard alone, `corrected` for that guard with corrected SiTU arithmetic, `dy` for all three incoming gradient packers and `all` for their combination. In the registered runs, `corrected_pairs` uses the SiTU derivative and SiTU gradient packer together, `guard_proj` enables just the two projection packers and `guard_both` combines them. Projection packing alone lost all four Muon groups. The registered combination keeps the original GEMM reduction order.

The [32-trial SiTU search](zsearch0.json) first evaluated `paired_corrected` at trial 10. It selected that path with paired stores and a split-K down weight gradient. The cache hit repeated zero trials and the search preserved RNG state. This was an isolated search with random dense gradients. The full-update comparisons above kept split-K disabled to preserve rounding. Projection packing remains an explicit Inductor option.

## Reproduction

Run from the repository root with Torch 2.15.0+cu132 and CuTe DSL 4.9. Use a fresh output directory and the same two GPUs for both orders. Keep the trace separate from unprofiled measurements.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
b=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    opt=adamw
    if [ "$i" = 1 ]; then opt=muon; fi
    python -P -m benchmarks.compare_dense_zero "$opt" "$b/azero$i.json" zero corrected
    python -P -m benchmarks.compare_dense_zero "$opt" "$b/azeroB$i.json" corrected dy all --reverse
    python -P -m benchmarks.compare_situ_local 512 "$opt" "$b/zreg$i.json" pairs corrected_pairs guard_proj guard_both
    python -P -m benchmarks.compare_situ_local 512 "$opt" "$b/zconfirm$i.json" pairs guard_both --reverse
done
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_dense_adjoint 512 "$b/zsearch0.json" --tune
CUDA_VISIBLE_DEVICES=1 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$b/ztrace1" python -P -m benchmarks.trace_dense_pack 512 "$b/ztrace1.json" --guards muon
python -P -m benchmarks.report_dense_zero "$b" "$b" --profile
python -P -m pytest -q tests/test_dense_scale_rounding.py tests/test_situ_joined.py tests/test_eden_projection.py --disable-warnings
```

All 51 targeted tests passed, including graph replay, signed zeros and tiny gradients. The archived JSON files suffice to rebuild the timing table without `--profile`. Rebuilding node timings requires the local Nsight SQLite export.
