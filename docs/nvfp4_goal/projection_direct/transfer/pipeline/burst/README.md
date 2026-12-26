# D512 output projection at 4K · output scaling and schedule selection

**Keep the [registered projection](../turns/README.md).** Neither board cleared the 1.35× single-call forward goal with its independently selected schedule. All eight forward groups at eight calls passed. All 16 backward groups for these selections passed 1.20×. The benchmark changes no runtime settings.

[Schedule rankings](screens.csv) · [Scale order](scale.csv) · [Paired timings including p95 and p99](paired.csv) · [Nine searches on both boards](ranking.csv)

## Training with dynamic operands

Each forward packs BF16 X[4096,512] and W[512,512] on the GPU. Both NVFP4 arms fit 4/6 scales with the registered 7,168-warp packer, use the same two-stage K128 GEMM, retain BF16 references and run 64×64 dW first with cooperative dX. Dynamic MXFP8 plan 1 is the baseline. Eight calls use eight sets of operands and gradients. No optimizer or neighboring layer is timed.

| GPU | Calls | Selected | MX F µs | NV F µs | F vs MX | B vs MX | F+B vs MX | F vs registered NV |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0_2_16_2 | 10.025 | 7.768 | 1.286× | 1.402× | 1.380× | 0.981× |
| 1 | 1 | 0_8_32_2 | 9.941 | 7.597 | 1.309× | 1.502× | 1.457× | 1.022× |
| 0 | 8 | 1_2_16_2 | 9.535 | 6.854 | 1.389× | 1.672× | 1.603× | 1.001× |
| 1 | 8 | 1_1_16_1 | 9.248 | 6.707 | 1.380× | 1.673× | 1.601× | 0.998× |

The independent MXFP8 comparison for registered NVFP4 measured 1.301–1.317× at one call and 1.389–1.393× over eight. Direct ratios in the final column come from separate pairs. Times are pooled medians per call. Ratios use the reciprocal median of four group latency ratios. Each group follows one of ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups, reversing the assignments on GPU 1. Each sample averages 12 replay pairs. The tables include 16 sample means per arm and pairing.

## Exact scaling

The [CuTe experiment](../../../../../../benchmarks/probe_projection_burst.py) tested scaling before BF16 conversion or using a packed BF16 multiply after conversion. The four configuration fields encode scale order (1 for after), panels per warp barrier, store mode and CTA stripe. Mode 2 writes pairs directly. Mode 8 uses all lanes for 16-byte writes. Mode 16 uses half a warp for 32-byte writes. Mode 32 combines two panels into full-warp 32-byte writes.

The scale is exactly 2⁻¹⁷. Before applying it, each E2M1 value times its normal E4M3 factor lies on a grid of spacing 2⁻¹⁰. The accumulator has magnitude at most 512 × (6 × 448)², below 2³². The smallest nonzero sum on the product grid is 2⁻²⁰. BF16 rounding commutes with the exponent shift in this range, including ties. Multiplication by a positive power of two preserves the sign of zero. This reasoning depends on this codec and fixed outer factors.

All 32 schedules on each GPU matched output, dX, dW and random stream advancement at both depths on changing inputs. The final measurements used four further draws, including one after timing. In the randomized screen the median paired benefit from moving the multiply ranged from −0.56% to +0.15%. No consistent speedup emerged.

## How much to trust the fastest screen sample

The [offline replay](../../../../../../benchmarks/report_projection_rank_replay.py) checked seven searches per card against the current kernel, plus two against its predecessor. Each search used 16 samples per schedule after four warmups. The first eight samples picked a provisional schedule. The next eight measured that same choice. The independent comparisons measured the winner across all 16.

| Baseline | Calls | Searches | Changed | First 8 | Next 8 | All 16, changed only | Independent, changed only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 1 | 14 | 14 | 1.031× | 0.996× | 1.033× | 0.985× |
| Current | 8 | 14 | 5 | 1.000× | 1.000× | 1.007× | 0.998× |
| Previous | 1 | 4 | 4 | 1.048× | 0.990× | 1.026× | 1.005× |
| Previous | 8 | 4 | 4 | 1.019× | 1.019× | 1.020× | 1.015× |

At one call only 4 of 14 selections beat the current kernel in a fresh pair. They won 19 of 56 groups. All 14 ran slower over eight calls in the original screen. In contrast, the four eight-call selections against the older kernel won 14 of 16 groups. These searches share a shape and two boards. They describe this timing protocol and cannot establish a general rule for other kernels.

### One schedule for both graph depths

The [second comparison](../../../../../../benchmarks/compare_projection_burst.py) required the eight-call screen median to match or beat the incumbent, then picked the lowest single-call median among eligible schedules. GPU 0 chose 0_1_16_1. GPU 1 chose 1_1_16_1. Fresh timing on both boards still favored the incumbent at both depths.

| GPU | Calls | F vs registered | F vs MX | B vs MX | F+B vs MX |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 0.998× | 1.278× | 1.412× | 1.377× |
| 1 | 1 | 0.966× | 1.304× | 1.517× | 1.459× |
| 0 | 8 | 0.998× | 1.391× | 1.674× | 1.605× |
| 1 | 8 | 0.996× | 1.379× | 1.676× | 1.604× |

Keep a separate direct confirmation against the incumbent before promoting a schedule. The evidence does not justify adding more store variants or using the second graph depth as an automatic acceptance rule. The [graph boundary profile](../panels/README.md) explains why sustained and isolated results differ.

## Reproduction

From the repository root with the RTX CuTe environment active on two idle HOME 5090s, use a fresh output directory. Both timing commands refuse to overwrite results.

```bash
set -eu
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3
export TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    rev=()
    if [ "$i" = 1 ]; then rev=(--reverse); fi
    python -P -m benchmarks.probe_projection_burst "$out/screen$i.json" "${rev[@]}"
    python -P -m benchmarks.probe_projection_burst "$out/pair$i.json" --screen "$out/screen$i.json" "${rev[@]}"
    python -P -m benchmarks.compare_projection_burst "$out/screen$i.json" "$out/confirm$i.json" "${rev[@]}"
done
python -P -m benchmarks.report_projection_burst "$out"
```

For offline audit of the archived records, run the following. The second command also reads the earlier studies in sibling directories.

```bash
python -P -m benchmarks.report_projection_burst
python -P -m benchmarks.report_projection_rank_replay
python -P -m pytest -q tests/test_projection_burst.py
```
