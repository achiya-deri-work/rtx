# Exact Muon with dual NVFP4 weight writeback

The [fifth Muon application](../../../../../benchmarks/situ_muon_pack.py) can publish both SiTU weight operands while updating the FP32 master. Complete routed layer throughput increased **6.05–6.13%** against current directional NVFP4 on two RTX 5090s. All eight paired groups improved. The optimizer itself was 1.14–1.22% faster. The backward result was essentially flat on GPU 0 and improved by 1.43% on GPU 1.

## Measured layer

E128, D768, H128, top four, 8,192 input tokens, 256 slots per expert. Both NVFP4 paths got the [same ordering dependency](../order/README.md). One update includes all six GEMMs, preparation of their operands, weighted reduction, route gradients, clipping and the full expert optimizer. Routes are preassigned. Other layers and shared experts are excluded. Numbers are CUDA event medians in µs over 16 observations of six replays per arm. Ratios use medians of four group ratios.

| Phase | GPU 0 current → delayed | Ratio | GPU 1 current → delayed | Ratio |
|---|---:|---:|---:|---:|
| Forward | 166.08 → 92.54 | 1.796× | 160.90 → 91.47 | 1.757× |
| Backward | 205.56 → 205.81 | 0.999× | 203.80 → 200.90 | 1.014× |
| Forward + backward | 371.60 → 298.58 | 1.245× | 364.65 → 292.39 | 1.248× |
| Muon | 1138.21 → 1125.15 | 1.011× | 1115.03 → 1101.72 | 1.012× |
| Complete update | 1510.17 → 1423.42 | 1.060× | 1479.66 → 1393.91 | 1.061× |

| Control | GPU 0 total | GPU 1 total |
|---|---:|---:|
| Separate update and pack at identical delayed scales | 1.0668× | 1.0649× |
| Current directional NVFP4 | 1.0605× | 1.0613× |
| Current square NVFP4 | 1.0570× | 1.0610× |
| Full MXFP8 | 1.2496× | 1.2565× |

Against all-six-GEMM MXFP8 the forward and backward ratios were 2.093× and 2.104× on GPU 0 and 2.107× and 2.143× on GPU 1. Weight preparation moved to the optimizer. These numbers apply only to that contract. The complete update misses 1.30× against MXFP8. The dynamic scorecard and public API are unchanged.

## Implementation and checks

[Protocol](protocol.md) · [GPU 0](pair0.json) · [GPU 1](pair1.json) · [Groups, p50, p95 and p99](timing.csv) · [GPU tests](../../../../../tests/test_situ_muon_pack.py)

The writer leaves five iterations and the gate/up matrix split intact. The final apply CTA reuses the preceding GEMM's shared memory. Each of eight warps processes one 16-column strip of the updated weight, fitting independent 1×16 groups in both orientations after rounding to BF16 on chip. Only the two payloads, scales, small peak summaries and FP32 master are stored in this kernel. The peak reduction publishes the decode factor used for that update and advances the maximum for the next update.

The screen chose unroll four on GPU 0 and two on GPU 1. Their timings were close. All schedules matched the standalone delayed encoder on master updates, momentum, outer factors and every payload and scale byte over changed graph replays at D768 and D1024. The layer test also compared activations, all gradients, RNG progression and clipping norm. A deliberately underscaled bank set the sticky range flag. The [checked trainer](../restart/README.md) covers recovery and same-process checkpoint restart. Gradient accumulation remains unqualified. A [separate learning study](../learning/README.md) isolates the scale policy. The [integrated comparison](../model/README.md) charges the complete decoder update.

## Reproduction

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_muon_pack.py
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_adam_pack "$out/pair0.json" --muon --pressure &
first=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_adam_pack "$out/pair1.json" --muon --pressure --reverse &
second=$!
wait "$first" && wait "$second" || exit 1
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_adam_pack "$out"
```
