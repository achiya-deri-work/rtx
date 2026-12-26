# D512 O projection at 4,096 tokens with fresh and prepared weights

Keep the registered joint packer. Giving every warp an activation tile first did not improve forward consistently. Even with both weight operands supplied free of charge and both activation packers tuned, neither GPU cleared the 1.35× single-call target. Eight distinct calls were faster with the current joint packer.

## Fresh weights

The [screen](screens.csv) covered the registered schedule and 28 alternatives per RTX 5090. Each alternative starts with one activation tile per warp. Remaining activation and weight tiles go to adjacent ranges in either order or to striped four-warp groups. Block size and grid size vary. Quantization, early signaling, GEMM and backward remain fixed. Each call count has its own winner by median forward time with backward replayed.

| GPU | Calls | Warps per block, total warps, mode | Forward vs MXFP8 | Backward vs MXFP8 | F+B vs MXFP8 | Forward vs registered NVFP4 |
|---|---:|---|---:|---:|---:|---:|
| 0 | 1 | 4, 6144, striped | 1.271× | 1.409× | 1.379× | 0.988× |
| 1 | 1 | 8, 8192, striped | 1.328× | 1.491× | 1.445× | 1.000× |
| 0 | 8 | 4, 6800, weight first in tail | 1.398× | 1.674× | 1.606× | 1.004× |
| 1 | 8 | 4, 7680, weight first in tail | 1.379× | 1.676× | 1.604× | 0.995× |

[Independent comparisons](paired.csv) passed 0/8 forward groups for one call, 8/8 for eight calls, and 16/16 backward groups at 1.20×. The last column uses direct pairs. Dividing ratios from different comparisons can give a different answer.

## Do prepared weights help?

Each format gets its own current packed weight and scales. NVFP4 needs 147,456 bytes per layer and MXFP8 needs 270,336. Both still pack the activation on every forward and replay their original backward using the same BF16 inputs. This isolates forward supply. There is no optimizer or training throughput measurement here.

| Calls | GPU | Fresh joint packing | Prepared W, fixed | Prepared W, tuned | Tuned NVFP4 vs fresh NVFP4 | Tuned MXFP8 vs fresh MXFP8 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 0 | 1.315× | 1.313× | 1.332× | 1.019× | 0.998× |
| 1 | 1 | 1.318× | 1.329× | 1.290× | 1.005× | 1.010× |
| 8 | 0 | 1.397× | 1.351× | 1.336× | 0.964× | 1.010× |
| 8 | 1 | 1.378× | 1.348× | 1.341× | 0.983× | 1.005× |

The first three ratios compare NVFP4 with MXFP8 forward under the same supply policy. Fresh controls come from the tuned run. The two rightmost columns directly measure the benefit of supplying W. Each format had 12 configurations, four warmups and 16 randomized screen samples per choice before independent validation. MXFP8 varies warps, persistent waves and vector width. NVFP4 varies warps and grid size.

[Supply comparisons](supply.csv) also charge an explicit weight refresh. With fixed packers the single-call ratio rose to 1.382–1.388× because the separate kernel hurt MXFP8 more. NVFP4 itself ran at 0.915–0.976× its own joint rate. This is why the split comparison cannot establish a speedup over the registered implementation.

## Checks and reproduction

Every supply candidate was checked against its own format on changed inputs. Held-out tests poison the weight buffers, refresh for the current version, and verify output, input gradient, weight gradient and RNG advancement before and after timing. Fixed runs showed zero net change in allocated bytes across timing. Each pair uses 12 replays per sample and four groups in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps. GPU 1 reverses sides. In supply JSON, mx and nv label sides A and B of the named comparison. The CSV maps both sides to the actual operands. Times are per call in microseconds.

Run from the repository root with Torch 2.15.0+cu132 and CuTe DSL 4.9.0. The report command without an argument audits the archived files offline.

```bash
set -eu
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3
export TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    rev=()
    if [ "$i" = 1 ]; then rev=(--reverse); fi
    python -P -m benchmarks.probe_projection_xfirst "$out/screen$i.json" "${rev[@]}"
    python -P -m benchmarks.probe_projection_xfirst "$out/pair$i.json" --screen "$out/screen$i.json" "${rev[@]}"
    python -P -m benchmarks.compare_projection_weight_supply "$out/supply$i.json" "${rev[@]}"
    python -P -m benchmarks.tune_projection_weight_supply "$out/tuned$i.json" "${rev[@]}"
done
python -P -m benchmarks.report_projection_xfirst "$out"
python -P -m pytest -q tests/test_projection_xfirst.py
```
