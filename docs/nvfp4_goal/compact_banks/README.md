# Current-scale E32 SiTU on two RTX 5090s

[Phase medians, p95, p99 and group counts](phases.csv) · [Preparation screen](screen.csv) · [Eight-trial tuning run](tuning.json) · [Gradient overlap](overlap.csv)

The registered `compact_cta` schedule improved **4K forward by 2.1–2.8% and the complete expert pass by 1.2–1.6%** over the original NVFP4 schedule. All eight interleaved groups improved in both measures. Both directions still miss 1.35× against full MXFP8. The default schedule is unchanged.

Each comparison includes dynamic packing of both expert matrices, input scatter, the gate/up and down projections, SiTU, FP32 combine and gradients of X, both matrices and route weights. E32 D512, H128, top four with equal loads. Fixed assignments isolate expert execution. Routing decisions, shared expert, optimizer and model convergence are outside these numbers. Both NVFP4 arms use current square 4/6 weights, row equalization, RHT16 for dW and the same [compiled stochastic rounding](../tail/precision/batch/speed/thorough/update/native/README.md). MXFP8 uses the same archived saved-activation plan with all six GEMMs in MXFP8.

| Tokens | GPU | Variant | F vs prior NV | B vs prior NV | F+B vs prior NV | F vs MX | B vs MX | F+B vs MX |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | [Registered scan](registered5-0.json) | 1.021 | 1.016 | 1.016 | 1.170 | 1.028 | 1.079 |
| 4,096 | 1 | [Registered scan](registered5-1.json) | 1.028 | 1.004 | 1.012 | 1.156 | 1.025 | 1.073 |
| 8,192 | 0 | [Scan prototype](layer0-0.json) | 0.972 | 1.004 | 0.994 | 1.210 | 1.251 | 1.237 |
| 8,192 | 1 | [Scan prototype](layer0-1.json) | 0.973 | 1.005 | 0.995 | 1.203 | 1.275 | 1.250 |
| 8,192 | 0 | [Original scan, dX first](dx0-0.json) | 0.987 | 1.026 | 1.013 | 1.227 | 1.272 | 1.257 |
| 8,192 | 1 | [Original scan, dX first](dx0-1.json) | 0.979 | 1.010 | 1.001 | 1.228 | 1.282 | 1.259 |

The two baselines have separate paired measurements. Speedup is the reciprocal median of the four candidate/control group ratios. Each group has four observations per arm of 24 CUDA Graph forward and backward pairs. Order is ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. GPU 1 reverses the labels. The original 4K prototypes on [GPU 0](layer5-0.json) and [GPU 1](layer5-1.json) improved joint throughput by 2.13% and 1.12%. The implementation changes forward only. Small differences in backward timings can include effects from the preceding forward.

The [parallel dY follow-up](dy/README.md) improved 8K backward by 2.0–2.2% on both GPUs. The original scan still wins at 8K.

## Schedule and scope

The [kernel](../../../rtx/kernels/situ_overlap.py) scans all three operands in one launch. Each 256-thread CTA scans eight rows of X or eight chunks of 1,024 BF16 weights and publishes one maximum. Three CTAs then reduce the independent ranges. Finally, a mixed grid packs both orientations of both banks and scatters X. All readers wait for the preceding launch. All three factors are fresh. The discarded two-launch variant repeated the final reduction in each pack CTA.

The [tuner](../../../rtx/autotune/situ_experts.py) offers the new candidate alongside the same register gate and corrected derivative using the previous gate-first scan. Only the full balanced 4K E32 top-four D512 square-weight H128 case uses search revision 32. The first-hit check measured 126.924 µs for the new candidate and 127.284 µs for its matched control in the eager graph. The new candidate won that search and the second call loaded the same winner. Use the paired compiled measurements above for performance claims.

Every prototype matched all 14 preparation outputs byte for byte at five input magnitudes. The compiled comparisons checked the forward result, all four gradients and final CUDA generator bytes under changed inputs, zeros, changed weights and a new route permutation. Each graph also passed the FP32 reference screen. The registered tests exercise the operator contract and changed indices on replay. No additional workload passes the original directional thresholds.

## Why the 8K schedule stays experimental

The 8K isolated preparation screen favored the compact scan, 18.48 vs 20.54 µs. In the [8K layer trace](trace0.json), the three preparation kernels took 14.0, 0.7 and 13.5 µs. The original four took 6.6, 1.0, 10.0 and 9.3 µs. The gate, down projection and combine each changed by less than 0.2 µs. The reversal is localized to preparation. The trace alone does not establish cache residency. The [4K trace](trace1.json) showed a lower forward span for the new schedule.

The [experimental backward](../../../benchmarks/situ_dynamic_pair.py) puts gate dW on a second stream and joins it after dX reduction. At 8K, submitting dX first produced 5.26 µs of median GEMM overlap. Both GEMMs ran longer, limiting the joint benefit. Submitting dW first lowered joint throughput on both cards. At 4K the two variants also included the compact scan and both lost to the original serial path. Neither fork enters the tuner. The [8K](prof0.json) and [4K](prof1.json) profile runs showed zero live allocator growth over 32 warm replays for each graph. These allocator deltas do not measure whole-model peak memory.

At 8K the original backward spent roughly 19.4 µs scattering dY, 12.9 µs building its token-axis operand and 18.7 µs each in the corrected derivative and final operand pack. Those are the larger remaining targets. Kernel medians exclude intervening gaps and can overlap.

## Reproduction

Run from the repository root with Torch 2.15.0+cu132, CuTe DSL 4.9.0 and Nsight Systems 2025.6.3 on HOME. Use a fresh output directory. The trace summaries use all 12 replays per phase. Keep the raw reports and SQLite files in the output directory.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for card in 0 1; do
    export CUDA_VISIBLE_DEVICES=$card
    idx=$((5*card))
    reverse=()
    if ((card)); then reverse=(--reverse); fi
    python -m benchmarks.probe_situ_compact_banks "$idx" "$out/screen$card.json"
    for variant in compact dx dw; do
        python -m benchmarks.compare_situ_compact_banks "$out" 0 5 --variant "$variant" "${reverse[@]}"
    done
    python -m benchmarks.compare_situ_compact_banks "$out" 5 --variant registered "${reverse[@]}"
    nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/prof$card" python -m benchmarks.profile_situ_compact_banks "$out/prof$card.json" "$idx"
    python -m benchmarks.report_situ_mx "$out/prof$card.sqlite" "$out/trace$card.json"
done
python -m benchmarks.report_situ_compact_banks --out "$out" --traces "$out"
python -m pytest -q tests/test_situ_compact_banks.py tests/test_situ_overlap.py tests/test_situ_partner_tile.py
```
