# D512 output projection at 4K · reciprocal and packing layout

[Fresh comparisons](paired.csv) · [Single-axis comparisons](ablation.csv) · [Rankings](screens.csv) · [Previous selection study](../burst/README.md)

## Changing the packer

The [experiment](../../../../../../benchmarks/probe_projection_reciprocal.py) keeps dynamic X and W packing, both 4/6 fits, FP32 error comparisons, the registered warp-local GEMM and backward unchanged in mathematical intent. It keeps the input BF16 pair available for the error FMA and varies four settings. The configuration fields give warps per CTA, grid warps, the XOR distance between lanes sharing one K16 group, and two mode bits. Bit 0 uses a single hardware reciprocal. Bit 1 uses byte permutations to assemble the four quantized pairs. The original 4_7168_16_0 entry always invokes the registered implementation.

The two outer factors are 1/128 and 1/1024. For finite inputs the scale code is clamped to 8 through 126 inclusive. On both HOME RTX 5090s, all 238 scale cases returned identical FP32 bits for the hardware reciprocal, the registered Newton refinement and the FP64 reciprocal rounded to FP32. The [offline audit](../../../../../../benchmarks/report_projection_reciprocal.py) independently reconstructs each scale from its E4M3 exponent and mantissa. The hardware instruction only promises an approximation. The benchmark checks the device before using the shorter path.

[Direct byte tests](../../../../../../tests/test_projection_reciprocal.py) compare every payload, scale and factor buffer on two CUDA streams using signed finite BF16 magnitudes, rounding boundaries, neighboring values and random inputs. Both cards passed all 36 schedules. The compiled screen checked output, dX, dW and RNG advancement at both depths. No gradient work moved into forward.

## Timing results

| GPU | Calls | Winner | MX F µs | NV F µs | F vs MX | B vs MX | F+B vs MX | F vs registered |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 4_7168_4_3 | 10.036 | 7.647 | 1.301× | 1.406× | 1.383× | 1.029× |
| 1 | 1 | 8_7168_16_3 | 9.988 | 7.529 | 1.326× | 1.490× | 1.450× | 0.998× |
| 0 | 8 | 4_7168_4_3 | 9.530 | 6.848 | 1.391× | 1.677× | 1.607× | 0.999× |
| 1 | 8 | 4_7168_1_3 | 9.364 | 6.642 | 1.414× | 1.657× | 1.598× | 1.005× |

The baseline uses dynamic MXFP8 plan 1. X has 4,096 rows and W has 512, both with 512 columns. Backward uses BF16 references, cooperative dX and 64×64 dW first. The eight-call workload uses distinct activations, weights, results and gradients. Selection uses 16 randomized sample means after four warmups, with real backward work between forward calls. Changing only the reciprocal gave a median 0.14–0.34% improvement across the four screens with 17 matched configurations per screen. The byte permutation effect varied from −0.64% to +0.29%.

The last column uses its own direct comparison. Ratios from different pairings do not compose. The 2.9% direct win on GPU 0 had four favorable groups but the same schedule failed every single-call group against the 1.35× MXFP8 target. Each fresh comparison has four groups in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order, with four seconds between groups and reversed assignments on GPU 1. The p50, p95 and p99 timings describe 16 sample means of 12 replay pairs per arm. Speeds use the reciprocal median of the four group latency ratios.

## Independent repeat

[Pinning GPU 0’s pick](../../../../../../benchmarks/compare_projection_reciprocal.py) at both depths reduced its single-call advantage over registered NVFP4 to 0.18% on GPU 0 and a 1.20% regression on GPU 1. Only three of eight groups favored the new schedule. The two single-call forward ratios versus MXFP8 were 1.277× and 1.305×. Eight-call forward reached 1.391× and 1.411×. Across the independent picks and the repeat, all 16 eight-call forward groups and all 32 backward groups passed. None of the 16 single-call forward groups passed.

**Keep the registered 7,168-warp packer.** Dropping reciprocal refinement adds a device-dependent condition for too little benefit. The [original graph trace](../turns/nodes.csv) measured about 2.43 µs of a 7.78 µs single-call forward outside the NVFP4 kernels on GPU 0. Future work should distinguish launch effects from kernel speed before adding more arithmetic variants.

## Reproduce

Use a fresh output directory on two idle HOME SM120 devices with the repository CuTe environment. For the offline audit use the archived directory with no argument to the reporting command.

```bash
set -eu
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3
export TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    rev=()
    if [ "$i" = 1 ]; then rev=(--reverse); fi
    python -P -m benchmarks.probe_projection_reciprocal "$out/screen$i.json" "${rev[@]}"
    python -P -m benchmarks.probe_projection_reciprocal "$out/pair$i.json" --screen "$out/screen$i.json" "${rev[@]}"
    python -P -m benchmarks.compare_projection_reciprocal "$out/screen$i.json" "$out/fixed$i.json" "${rev[@]}"
    python -P -m pytest -q tests/test_projection_reciprocal.py
done
python -P -m benchmarks.report_projection_reciprocal "$out"
```
