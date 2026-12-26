# Last-use cache hints in registered H128 backward

The new schedule won all 24 backward and all 24 combined timing groups against the previous NVFP4 schedules. Backward was 1.16–2.49% faster. E36 passes both speed targets on both HOME 5090s. E32 misses both, and E64 misses forward. [Coverage](../coverage.csv) remains 22/30.

[GPU 0](streamreg0.json) · [GPU 1](streamreg1.json) · [BF16 GPU 0](streambf0.json) · [BF16 GPU 1](streambf1.json) · [Benchmark](../../../benchmarks/compare_situ_paired_fma.py) · [Prototype](../paired_fma/cache/README.md)

## How the comparison works

The experimental `paired_stream` schedule uses an L2 evict-first hint on the final vector reads of dZ and saved gate/up in the derivative. The scatter kernel hints the FP32 upstream gradient when computing route gradients and storing its BF16 copy. The BF16 path retains normal loads because another consumer can still use the data. The change gives the cache a preference. Timing alone cannot establish which lines were retained.

All rows use dynamic square weight scaling, RHT16 and joint scatter. The regular comparison uses FP32 output and upstream gradient. The prior NVFP4 schedule is `paired_fma` on E32. E36 and E64 used `paired_wide`, so their gains include the [derivative change](../paired_fma/README.md). Top-level speed ratios compare with full MXFP8. Inside `incumbent`, the control labeled `mx` is the prior NVFP4 implementation.

| GPU | Experts | Local tokens | B vs prior | F+B vs prior | F vs MX | B vs MX | F+B vs MX |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 8,192 | 1.0249× | 1.0171× | 1.2627× | 1.2319× | 1.2425× |
| 1 | 32 | 8,192 | 1.0116× | 1.0060× | 1.2514× | 1.2477× | 1.2504× |
| 0 | 36 | 7,680 | 1.0130× | 1.0103× | 1.3743× | 1.6732× | 1.5740× |
| 1 | 36 | 7,680 | 1.0207× | 1.0137× | 1.3853× | 1.7333× | 1.6191× |
| 0 | 64 | 4,096 | 1.0216× | 1.0174× | 1.2694× | 1.8511× | 1.6304× |
| 1 | 64 | 4,096 | 1.0150× | 1.0083× | 1.2643× | 1.8896× | 1.6504× |

The separate BF16 comparison rounds the layer output and receives BF16 gradients on both sides. It uses `paired_fma` as the previous NVFP4 schedule on both shapes. E32 reached 1.239–1.241× forward and 1.409–1.455× backward against MXFP8. E64 reached 1.240–1.249× and 1.947–1.962×. The different boundary changes the cost of both implementations. These measurements stay outside the 30-shape scorecard.

## Validation and tuning

Each arm includes packing, both projections, combine, dX, both weight gradients and route gradients with fixed assignments. Four interleaved groups with four-second gaps give 16 observations per arm of 12 graph replays each. GPU 1 reverses capture and comparison order. On three changing inputs the NVFP4 schedules agreed byte for byte in output, four gradients and final CUDA RNG state. A separate FP32 oracle screens numerical error. The latest targeted GPU suite passed 115 tests. These checks establish no new training result.

All 24 [first-hit trials](streamtune.json) succeeded on GPU 0. E32 and E36 picked the new schedule. E64 picked the prior one by about 0.13% over the runner-up. A [fresh process](streamreload.json) recovered all three winners with unchanged trial journals. The measured fastest schedule and the winner of a short search can differ.

## Reproduction

Run on otherwise idle cards. The [reverse patch](before_stream.patch) restores the previous runtime sources in a scratch copy before applying older study patches.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_paired_fma "$out/streamreg0.json" 6 0 1 --stream
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_paired_fma "$out/streamreg1.json" 1 0 6 --stream --reverse
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_paired_fma "$out/streambf0.json" 0 6 --stream --bf16
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_paired_fma "$out/streambf1.json" 6 0 --stream --bf16 --reverse
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_partner_tile "$out/streamtune.json" 0 6 1 --first-hit
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_overlap.py tests/test_situ_register_gate.py tests/test_situ_partner_tile.py tests/test_situ_scatter_dy.py tests/test_eden_banks.py tests/test_situ_step.py
```
