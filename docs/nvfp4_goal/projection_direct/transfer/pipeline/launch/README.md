# D512 O projection at 4K · launch settings

**Keep the registered launch.** Early programmatic dependent launch (PDL) was the only change with a repeatable advantage across the eight-call screens, and the existing kernel already uses it. The single-call 1.35× forward requirement remains open.

[Paired medians and tails](paired.csv) · [Screen rankings](screens.csv) · [Matched changes](ablation.csv) · [GPU 0 graph inspection](attrs0.json) · [GPU 1 graph inspection](attrs1.json)

## Confirmed against dynamic MXFP8

The [screen](../../../../../../benchmarks/probe_projection_launch.py) selected a forward launch for each graph depth using forward latency with real backward traffic. Both cards selected the plain grid with early PDL and default memory preferences at eight calls. The [repeat](../../../../../../benchmarks/compare_projection_launch.py) pinned this choice on both cards for each graph depth.

| Run | GPU | Calls | F vs MX | B vs MX | F+B vs MX | F vs registered NV | F groups ≥1.35× vs MX |
|---|---:|---:|---:|---:|---:|---:|---:|
| Selected | 0 | 1 | 1.284× | 1.402× | 1.379× | 1.008× | 1/4 |
| Selected | 1 | 1 | 1.306× | 1.500× | 1.451× | 1.016× | 0/4 |
| Selected | 0 | 8 | 1.390× | 1.672× | 1.603× | 0.997× | 4/4 |
| Selected | 1 | 8 | 1.378× | 1.672× | 1.600× | 0.996× | 4/4 |
| Repeat | 0 | 1 | 1.247× | 1.416× | 1.376× | 1.001× | 0/4 |
| Repeat | 1 | 1 | 1.318× | 1.513× | 1.465× | 0.997× | 1/4 |
| Repeat | 0 | 8 | 1.386× | 1.677× | 1.606× | 0.997× | 4/4 |
| Repeat | 1 | 8 | 1.382× | 1.674× | 1.601× | 0.996× | 4/4 |

Direct comparisons between the two NVFP4 arms and comparisons with MXFP8 use separate timing groups. The registered control reached 1.298× and 1.302× forward at one call and 1.394× and 1.388× at eight in this session. Across selection and repeat, dropping the explicit unit cluster won just two of sixteen direct eight-call groups. All 32 selected and repeat backward groups cleared 1.20×. No backward work changed.

## What reached the GPU

The [driver inspection](../../../../../../benchmarks/inspect_projection_launch.py) queried the nodes of a separate two-kernel CUDA graph for each of 36 configurations per GPU. It checked the dynamic cluster dimensions, required dimensions, shared-memory preference and edge type. The pack had 1,792 blocks of 128 threads and 35 registers per thread. The GEMM used 128 blocks of 320 threads, 166 registers per thread and 70,672 dynamic shared bytes. Neither function reported local memory. Requesting a carveout is a preference. The driver attributes do not establish the physical L1 partition.

The configuration fields are the unit cluster flag, pack signal, pack carveout and GEMM carveout. A signal of 0 uses a full dependency, 1 signals before work and 2 signals after each warp's first job. Both PDL paths wait before the first packed load. For carveouts, −1 uses the default, 0 favors L1 and 100 favors shared memory. The GEMM always needs at least its allocated shared memory. Packed input, packed weight, scale, factor and output buffers were checked byte for byte against the registered pack and GEMM on three draws. The compiled training screen also checked output, dX, dW and stochastic generator progression at both graph depths.

## Paired screen effects

With the other three fields held fixed, early PDL beat a full dependency in all 24 eight-call comparisons and a later signal in all 24. Its median advantage over a full dependency was 4.77% on GPU 0 and 4.67% on GPU 1. At one call the corresponding advantages were +0.07% and −0.41%. The matched screen effects of changing cluster or memory preferences were all below 1.2% in magnitude. These observations rule out a robust win from the tested launch preferences. They do not account for every interval outside the kernels in the [boundary trace](../panels/README.md).

Each dynamic forward packs BF16 X[4096,512] and W[512,512] from scratch. MXFP8 uses plan 1. NVFP4 uses the same 4/6 fits, fixed factors, 7,168 pack warps, warp-local output and BF16 sources for cooperative dX and 64×64 dW first. The eight-call graphs have eight independent sets of tensors. The screen uses four warmups and 16 randomized samples. Fresh comparisons use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps and reversed assignments on GPU 1. Each arm has 16 sample means of 12 replay pairs. Ratios are reciprocal medians of four within-group candidate-to-control latency ratios.

## Reproduction

Use the repository Torch 2.15.0+cu132 and CuTe 4.9 environment on idle HOME GPUs. The benchmark adjusts the CuTe launch arguments only during compilation of its own consumer. It leaves runtime defaults unchanged.

```bash
set -eu
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3
export TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    rev=()
    if [ "$i" = 1 ]; then rev=(--reverse); fi
    python -P -m benchmarks.probe_projection_launch "$out/screen$i.json" "${rev[@]}"
    python -P -m benchmarks.probe_projection_launch "$out/pair$i.json" --screen "$out/screen$i.json" "${rev[@]}"
    python -P -m benchmarks.inspect_projection_launch "$out/attrs$i.json"
    python -P -m benchmarks.compare_projection_launch "$out/screen$i.json" "$out/fixed$i.json" "${rev[@]}"
done
python -P -m benchmarks.report_projection_launch "$out"
python -P -m pytest -q tests/test_projection_launch.py
```
