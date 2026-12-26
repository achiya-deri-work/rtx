# Packing the D512 projection input inside attention

**Keep the dedicated NVFP4 pack at 4,096 tokens.** On two HOME RTX 5090s, writing a second copy of O in NVFP4 cost 1.42–1.50 µs in the attention producer. The [earlier supply experiment](../supply/README.md) allowed only 0.44–0.61 µs. Timing attention and projection together confirmed a net slowdown of 0.36–0.41 µs. The full path includes dynamic W quantization in every call.

MXFP8 went the other way. Adding its activation pack to attention cost 0.64–0.65 µs and saved 0.52–0.55 µs overall. The paired change is around 1.5%. Treat it as a candidate for a future compiled training comparison. These are forward CUDA graphs with the usual training saves. No backward or model update was timed here.

## Paired results

Medians in microseconds per call on [GPU 0](attfull0.json) and [GPU 1](attfull1.json). Within each row, the speed column divides the first time by the second using paired group medians. Times use all samples.

| Comparison | GPU 0 µs | GPU 1 µs | Speed GPU 0 / 1 |
|---|---:|---:|---:|
| Attention alone → also write NVFP4 | 27.274 → 28.773 | 26.244 → 27.668 | 0.948× / 0.948× |
| Attention alone → also write MXFP8 | 27.273 → 27.924 | 26.240 → 26.877 | 0.977× / 0.976× |
| NVFP4 chain, separate → fused X | 33.120 → 33.532 | 31.997 → 32.354 | 0.988× / 0.989× |
| MXFP8 chain, separate → fused X | 35.543 → 34.998 | 34.290 → 33.766 | 1.016× / 1.016× |
| RTX attention with separate packs, MXFP8 → NVFP4 | 35.534 → 33.089 | 34.299 → 32.003 | 1.073× / 1.072× |
| SDPA with separate packs, MXFP8 → NVFP4 | 36.522 → 34.182 | 35.306 → 33.040 | 1.068× / 1.068× |
| SDPA → RTX attention, separate NVFP4 | 34.201 → 33.162 | 33.034 → 32.003 | 1.032× / 1.032× |
| RTX attention, fused MXFP8 → separate NVFP4 | 34.984 → 33.167 | 33.780 → 32.005 | 1.056× / 1.055× |

The isolated projection target remains open. Subtracting an independently timed attention kernel from a chain of kernels would assume identical cache state and launch overhead. The measured ratios in the last rows apply to the entire chain.

## What the kernels did

Each graph starts with the same BF16 Q, K and V. The test builds them from random BF16 projections using QK RMSNorm and FP32 compact RoPE outside timing. It uses eight sequences of length 512, eight heads of width 64 and bidirectional attention. The control runs RTX BF16 attention with a 128×64 tile and 128 threads. A separate comparison uses Torch SDPA with gradient tracking, as in the encoder. Both paths produce contiguous O for the 512×512 projection.

The experimental CuTe epilogue keeps the BF16 output and FP32 log-sum-exp. It reads the rounded BF16 output tile in eight-element lane fragments. Adjacent lanes compute a common E4M3 scale for 16 NVFP4 elements with the same 4/6 error comparison as the dedicated pack. MXFP8 uses four lanes per 32 elements and an E8M0 scale rounded toward infinity. Both write the native scale layout. A separate weight pack runs before the same GEMM. The standalone alternatives pack X and W together. NVFP4 uses the two-stage K128 cooperative pipeline with a dependent launch. MXFP8 uses schedule 1 from the projection study.

The extra NVFP4 work includes comparing the two reconstructions for each block. This comparison preserves that arithmetic throughout. It cannot separate the cost of the reconstruction from register pressure, synchronization or store layout. The result favors keeping a dedicated pack as the simple control. A future proposal would need a repeatable reduction in combined time at identical precision before adding a tuner option.

The benchmark allocates disjoint regions of one buffer for BF16 O, codes, scales and a trailing guard. Only the benchmark binds its own subclass and private in-memory compilation cache. On seeds 742–745 with changing QKV and W, all BF16 outputs, log-sum-exp values, packed bytes, scales and projected outputs matched the respective standalone RTX paths exactly. The guards stayed intact. The RTX and SDPA attention outputs differed by 0.147% relative L2 or less after rounding to three decimal places. The SDPA checks use the corresponding SDPA reference. These checks do not measure training loss.

## Reproduction

Use the [study environment](../../../../masked_e32/protocol.md) with the GPU benchmarking skill's scripts on the Python path. Each pair has four groups with four-second gaps. The orders are ABBABAAB, BAABABBA, BAABABBA and ABBABAAB. GPU 1 swaps the two arms. Each recorded millisecond sample averages eight CUDA graph replays. Each graph contains 16 calls. Divide the stored times by 16 to obtain milliseconds per call. The repeated calls reduce the influence of graph boundaries on sub-microsecond differences. The harness warms both arms outside the measured samples.

```bash
export PYTHONPATH="$PWD:$HOME/.codex/skills/gpu-benchmarking/scripts"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_projection_attention /tmp/attfull0.json
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.probe_projection_attention /tmp/attfull1.json --reverse
```

The probe also accepts an explicit tile and a correctness-only run with `--check`. The archived pairs use the default tile on both boards. The workloads repeat a single layer with resident inputs and scratch. They give no full-model throughput estimate.
