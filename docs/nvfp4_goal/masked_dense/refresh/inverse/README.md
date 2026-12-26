# D512 gradient normalization at 8K

The two-term reciprocal with directed scale construction saved **14.17 µs** in the [profiled kernels](nodes.csv). The [full update](updates.csv) won 13 of 16 groups against [zero-aware packing](../zero_guard/README.md). Its advantage varied from effectively zero to 0.35%. Keep it experimental. D512 Muon remains 82–92 µs short of 1.25× matched MXFP8 using pooled wall medians.

| Update / MXFP8 | Control | Two-term reciprocal | Directed scale | Both | Both vs control |
|---|---:|---:|---:|---:|---:|
| [AdamW](iinv0.json) | 1.32120× | 1.32388× | 1.32214× | 1.32429× | +0.237% |
| [AdamW reversed](irev0.json) | 1.32157× | 1.32053× | 1.32237× | 1.32135× | −0.002% |
| [Muon](iinv1.json) | 1.23152× | 1.23130× | 1.22996× | 1.23279× | +0.053% |
| [Muon reversed](irev1.json) | 1.22974× | 1.23300× | 1.23195× | 1.23381× | +0.348% |

The four comparisons repeat the same seed 741, six-block bidirectional D512 model, QK RMSNorm and 16 × 512 masked-byte inputs. Each optimizer used its original RTX 5090 with the same recipe and a matched MXFP8 arm. Each order includes 12 warmup updates and four paired timing groups separated by four seconds. Each group includes four windows of 32 full updates per arm. All 524 training readings and five validation checks reproduced each precision's archive. NVFP4 candidates matched the control's RNG and optimizer state at every check. Fixed-token loss relative to MXFP8 is unchanged.

## Where the time went

The [separate Muon trace](invtrace1.json) covers updates 13–24. Each entry sums six calls per update, averaged across the 12 updates. Only the four affected families are included.

| Kernel | Control µs | Both µs |
|---|---:|---:|
| SiTU derivative, gate and up | 296.98 | 292.74 |
| Down dY packing | 48.67 | 47.64 |
| QKV dY packing | 82.12 | 75.44 |
| O dY packing | 33.48 | 31.26 |

## Arithmetic and scope

The [two-term reciprocal](../../../../../rtx/kernels/eden_inverse.py) shares a high and a low term across 16 values. Decrement the positive reciprocal estimate by two representable values to keep the residual positive. Compute the low term as the high term times the fused residual 1 − high × divisor. Each input then needs one multiply by the low term and one fused multiply-add with the high term. Both products agree on the sign at zero. The existing guard retains ordinary FP32 division outside the safe range. This method is specific to five-bit significands in the intermediate scale. The independent [directed multiply](../../../scale_rz/README.md) constructs that scale. Neither change alters the FP4 format, Hadamard signs, reduction order or scale draws.

[GPU 0](iaudit0.json) and [GPU 1](iaudit1.json) each compared all 2²³ significand patterns against all 16 divisor significands at three exponent pairs, plus both zero signs. The check found zero differing bits against PTX div.rn.f32. The audit samples exponents. The [pack tests](../../../../../tests/test_eden_split_inverse.py) also cover small and large fallback inputs, two orientations and signed zero.

## Reproduce

Run from the repo root with Torch 2.15.0+cu132, CuTe DSL 4.9 and the original two HOME 5090s. The standalone timing and traced processes use fresh files.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
root=$(mktemp -d)
b="$root/inverse"
mkdir "$b"
ln -s "$PWD/docs/nvfp4_goal/masked_dense/refresh/zero_guard" "$root/zero_guard"
for i in 0 1; do
  (
    export CUDA_VISIBLE_DEVICES=$i
    opt=adamw
    if [ "$i" = 1 ]; then opt=muon; fi
    python -P -m benchmarks.eden_split_inverse "$b/iaudit$i.json"
    python -P -m benchmarks.compare_eden_inverse "$opt" "$b/iinv$i.json"
    python -P -m benchmarks.compare_eden_inverse "$opt" "$b/irev$i.json" --reverse
  ) &
done
wait
CUDA_VISIBLE_DEVICES=1 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$b/invtrace1" python -P -m benchmarks.compare_eden_inverse muon "$b/invtrace1.json" --trace
python -P -m benchmarks.report_eden_inverse "$b" --sqlite "$b/invtrace1.sqlite"
python -P -m pytest -q tests/test_eden_split_inverse.py
```
