# Sliding-window MXFP8 on SM120

Run `CUDA_VISIBLE_DEVICES=0 python -m benchmarks.benchmark_mxfp8_window`
from the repository root. See [the API guide](flash_attention.md#sliding-window-mxfp8-attention)
for training, inference and decoder cache semantics.

## Measurement

RTX 5090, rank 0, Torch 2.15.0+cu132 and CuTe DSL 4.9.0. The clean
checkout included the sliding-window patch on top of `b4e32b3`. These are
warm CUDA graph timings in microseconds. Eight blocks alternate traversal
order with 15 replays per timing. Each column reports a median. The ratios
use the sum of separate forward and backward medians. Inputs are BF16
with eight query heads. MHA uses eight KV heads and GQA uses two.
RTX includes operand packing and the straight-through adjoint. The
baseline is PyTorch BF16 Flash `varlen_attn` with the same window.
Inference uses the direct RTX forward-only API. Training uses the
window-specific default schedules without offline calibration.

| Lengths | Heads | Window | RTX inference | RTX F | RTX B | Torch F | Torch B | F+B speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 4 × 4096 | MHA64 | 128, 128 | 47 | 55 | 154 | 91 | 221 | 1.49× |
| 4 × 4096 | MHA64 | 512, 512 | 98 | 116 | 318 | 261 | 505 | 1.76× |
| 4 × 4096 | GQA64 | 255, 0 | 35 | 44 | 160 | 88 | 232 | 1.57× |
| 4 × 4096 | MHA128 | 512, 512 | 230 | 256 | 705 | 421 | 983 | 1.46× |
| 4 × 4096 | GQA128 | 511, 0 | 97 | 124 | 528 | 240 | 653 | 1.37× |
| Ragged A | MHA64 | 128, 128 | 47 | 55 | 147 | 85 | 205 | 1.44× |
| Ragged B | GQA128 | 511, 0 | 102 | 128 | 527 | 242 | 661 | 1.38× |

Ragged A repeats [513, 1021, 2048, 4095] twice. Ragged B uses
[8192, 4096, 3072, 1024]. Compared with unrestricted RTX MXFP8
attention, preserving causal mode for the causal cases, the window cut
F+B time by factors of 2.62–7.35. That comparison changes visibility.
These timings exclude projection layers, JIT compilation, tuning and
optimizer updates. They do not establish model convergence.

## Schedule selection and checks

In the development sweep, the original schedule left D128 backward
near the Torch baseline. For MHA128 with 512 keys on each side, reloading selected
fragments reduced measured backward from 999 to 705 microseconds. For
GQA128 with 511 past keys, sharing a KV tile across four query heads
reduced it from 613 to 526 microseconds. D64 favored narrower forward
panels on short windows. The initial schedules reflect these observations.
A small fixed set may suffice for uniform inputs. The explicit tuner
retains alternatives for different GPUs and length distributions.

[Tests](../tests/test_mxfp8_window.py) compare with an independent dense
reference that emulates online probability rounding, sequence-local
MXFP8 scales, dO quantization and the dS adjoint. They also cover changed
offsets on CUDA graph replay, fullgraph compilation, Torch dispatch, plan
reuse and rolling decode. All 17 window tests passed on Torch 2.14.1 and 2.15.0.
Rank-0 Compute Sanitizer memcheck reported zero
errors across four packed cases with head widths 64 and 128, including
empty slots and asymmetric cross-attention.
