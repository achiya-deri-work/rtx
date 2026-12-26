# E32 backward in six decoder blocks

**Scope.** Attention is causal. The MoE balances over the flattened batch, including later positions. Validation measures next-byte prediction with that information available. [Routing audit and E32 prefix checks](stack/profile/README.md)

[Registered E32 backward](registered/README.md) improved isolated SiTU backward by 9.2–11.6% over generic NVFP4. Six-block AdamW steps improved by 0.49–0.77% on GPU 0 with exact agreement through 524 updates. 8K backward clears the MXFP8 target. Forward and 4K backward remain open.

The [isolated profile](../e32_profile/README.md) traced most of the backward regression to running generic backward after a forward-only search. The recovered schedule makes a smaller difference to a model. Under AdamW the six routed banks saved 48 µs at 4K and 82 µs at 8K in a complete decoder backward. The 4K layer still misses the 1.35× target.

## Same NVFP4 math, different scheduling

GPU 0 is an RTX 5090. Both arms use the same optimizer summaries and [cached forward preparation](../e32_peaks/README.md). Each timing is a median in ms. The final column uses four paired groups, so it can differ slightly from the ratio of pooled medians.

| Optimizer and tokens | Generic B | E32 B | Generic step | E32 step | Paired step speedup |
|---|---:|---:|---:|---:|---:|
| [AdamW 4K](floor0.json) | 4.008 | 3.961 | 8.826 | 8.761 | 1.0071× |
| [AdamW 8K](init0.json) | 7.015 | 6.934 | 14.045 | 13.974 | 1.0054× |
| [Muon 8K](mun0.json) | 7.018 | 6.930 | 17.221 | 17.158 | 1.0034× |

The [study pass](../../../../benchmarks/situ_e32_decoder_graph.py) follows tensor edges through each routed bank. It preserves the original Inductor seed array, index, signs and rounding offsets. Reconstructing the other draws avoids materializing 27 or 54 MiB of FP32 random outputs over six layers. These sizes describe generated tensors. Actual DRAM traffic depends on cache reuse. The hidden gradient overlaps down dW. The final dX reduction can start during gate/up dW. At 8K dY preparation also splits across streams. The pass verifies that each bank matched once for each product pair.

## MXFP8 versus NVFP4 across the decoder

GPU 1 is a second RTX 5090. MXFP8 and NVFP4 each cover QKV, output projection, shared SiTU and routed SiTU in both directions. Both use causal BF16 SDPA with paired QK RMSNorm and FP32 rotary tables. Router, residual path, head, clipping and optimizer are included. The columns show phase medians for MXFP8 → NVFP4 in ms, then thousands of tokens/s from median step times and the paired speedup. Compare arms within a row.

| Optimizer and tokens | Forward | Backward | Optimizer | k tokens/s | Step speedup |
|---|---:|---:|---:|---:|---:|
| [AdamW 4K](floor1.json) | 3.313 → 3.182 | 4.063 → 3.834 | 1.491 → 1.504 | 462 → 480 | 1.039× |
| [AdamW 8K](init1.json) | 5.626 → 5.385 | 7.264 → 6.758 | 1.492 → 1.501 | 569 → 602 | 1.056× |
| [Muon 8K](mun1.json) | 5.661 → 5.388 | 7.266 → 6.762 | 4.510 → 4.519 | 469 → 492 | 1.046× |

## Checks and scope

TinyStories next-byte decoder with 49,106,700 parameters, D512, 8 heads of width 64, 32 experts of width 128, top four and one shared expert of width 512. The 4K and 8K batches have 8 and 16 sequences of length 512. Each comparison uses seed 731, identical initial parameters, consecutive training data and 16 disjoint held-out batches. Compare precisions within each row. Larger batches consume twice as much training data.

| Optimizer and tokens | MX loss | NV loss | MX accuracy | NV accuracy |
|---|---:|---:|---:|---:|
| AdamW 4K | 1.28263 | 1.27922 | 61.458% | 61.711% |
| AdamW 8K | 1.06826 | 1.06779 | 67.214% | 67.161% |
| Muon 8K | 1.04707 | 1.06840 | 67.935% | 67.365% |

Muon uses five iterations, with separate routed matrices and the same AdamW settings for the remaining non-Muon parameters. The optimizer recipe stays fixed within each comparison.

At steps 12, 140, 268, 396 and 524 the two NVFP4 schedules check exact model weights, master weights, optimizer state, RNG state, current peak summaries, validation metrics and the complete training loss, accuracy and gradient norm history. The [evidence test](../../../../tests/test_situ_e32_decoder.py) also compares the NVFP4 history and validation across boards and recomputes all paired speedups. One short seed per setting provides a trajectory check. Longer convergence and generalization remain open.

Torch 2.15.0+cu132, fullgraph Inductor with a manual outer CUDA graph containing the update. During initial capture the allocator queried a captured event when initializing the generator at the backward seed draw. The [study helper](../../../../benchmarks/situ_e32_capture.cpp) requests Philox state with zero increment before the first stream fork on both arms. It retains normal stream lifetime tracking. This helper and the schedule override are local to this harness.

Each arm performs 12 startup updates then 16 timed groups of 32 consecutive updates. Four rounds use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between rounds. Reverse swaps labels. Each step sample includes staging and metric clones. Phase events read the last update of each sample. Validation, compilation and graph setup are excluded. The paired ratio is the reciprocal median of the four candidate/control median time ratios.

## Reproduce

Run from the repository root with the two profiled board UUIDs, matching cached plans, CUDA 13.2, a C++ toolchain and the local TinyStories byte shard. The output paths must be new.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
driver=benchmarks.compare_situ_e32_decoder
CUDA_VISIBLE_DEVICES=0 python -m "$driver" floor0.json --control prior --tokens 4096
CUDA_VISIBLE_DEVICES=1 python -m "$driver" floor1.json --control mx --tokens 4096 --reverse
CUDA_VISIBLE_DEVICES=0 python -m "$driver" init0.json --control prior --reverse
CUDA_VISIBLE_DEVICES=1 python -m "$driver" init1.json --control mx
CUDA_VISIBLE_DEVICES=0 python -m "$driver" mun0.json --control prior --opt muon --reverse
CUDA_VISIBLE_DEVICES=1 python -m "$driver" mun1.json --control mx --opt muon
```
