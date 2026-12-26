# E32 gradient reuse at 8K

The BF16 gradient entering the shared and routed experts was promoted to FP32. Both routed packers rounded it back to BF16 before use. In the [initial comparison](updates.csv), reading the original BF16 tensor saved 64.5 µs of backward time with AdamW and 68.6 µs with Muon plus AdamW per six-block update. It improved wall time in all eight paired groups.

| Schedule | AdamW backward | Muon backward | AdamW full update | Muon full update |
|---|---:|---:|---:|---:|
| [Previous schedule](../concurrent/README.md) | 3.985 ms | 3.876 ms | 8.157 ms | 9.863 ms |
| Reuse BF16 | 3.920 ms | 3.808 ms | 8.094 ms | 9.792 ms |
| Also overlap with shared down | 3.922 ms | 3.808 ms | 8.086 ms | 9.799 ms |
| Also overlap with shared gate/up | 3.916 ms | 3.806 ms | 8.099 ms | 9.805 ms |

Values are medians on [GPU 0](egrad0.json) and [GPU 1](egrad1.json). Overlap with shared down gained another 0.11% on GPU 0 and lost 0.02% on GPU 1. Keep both overlap variants in the benchmark only. The token-axis transform and the shared expert use different random signs, so the two branches still prepare independent operands.

## Complete updates with matched MXFP8

| GPU and optimizer | NVFP4 schedule | Gain over concurrent NVFP4 | Forward | Backward | Full step vs MXFP8 | Time to save for 1.25× |
|---|---|---:|---:|---:|---:|---:|
| [0 AdamW](ecast0.json) | Layer cast | 0.42% | 2.668 ms | 3.955 ms | 1.1913× | 383 µs |
| [0 AdamW](edirect0.json) | Compiler reuse | 0.89% | 2.660 ms | 3.920 ms | 1.1998× | 329 µs |
| [1 Muon](ecast1.json) | Layer cast | 0.33% | 2.602 ms | 3.840 ms | 1.1527× | 755 µs |
| [1 Muon](edirect1.json) | Compiler reuse | 0.66% | 2.599 ms | 3.811 ms | 1.1542× | 767 µs |

Both schedules beat concurrent NVFP4 in eight of eight groups each. Neither reached 1.25× MXFP8 in any group. Use the compiler pass as the next test schedule. Phase values are medians of the last replay in each window. The remaining gap uses pooled wall medians from each row’s own run, so it can vary independently of the paired speed ratio. The [scorecard](../../../bidi_targets.csv) has the corresponding MXFP8 phases and percentiles. All five checks matched each precision's own live control and all 524 training readings matched the archive. These comparisons leave the [fixed-token training gap](../../../masked_penalty.md) open.

## Backward preparation

The [per-step breakdown](preparation.csv) covers NVFP4 updates 13–24 from the [phase traces](../../../bidi_phases/README.md). Each column measures microseconds per six-block update. Overlapping kernels split busy time. These are measured costs, not estimates of recoverable time.

| Work | GPU 0 µs | GPU 1 µs |
|---|---:|---:|
| QKV and O gradient packing including peaks | 256.2 | 249.1 |
| Shared plus routed SiTU derivatives | 215.8 | 209.4 |
| Routed output gradient packing and scatter | 120.3 | 113.6 |
| Routed gate and up packing with factor restoration | 112.2 | 107.3 |
| Shared joint operand packing | 91.6 | 87.3 |
| Routed down packing | 61.7 | 58.1 |
| Shared dual gradient | 49.5 | 46.4 |
| Remaining expert peak reductions | 49.0 | 47.5 |

Rebuild with `python -P -m benchmarks.profile_e32_gradient_reuse docs/nvfp4_goal/masked_e32/stack/gradient_reuse "$b" --detail` using the existing trace directory. The report checks the sum against the corresponding NVFP4 preparation total on each replay.

## Reproduction

Follow the [concurrent forward protocol](../concurrent/protocol.md) with the same data, per-sample Sinkhorn, pooled quota repair, QK RMSNorm, FP32 RoPE and seed 741. Use one idle HOME RTX 5090 per process. Each arm runs 524 complete updates. The NVFP4 controls use the same optimizer, stochastic rounding, and QK/O input-gradient policy throughout. The benchmark compares every training reading against the archive and checks validation, RNG and optimizer state against a live control after warmup and each of four groups. The CUDA graph excludes validation. The screen directly rewrites the six BF16 promotions. Two further comparisons include live, fully optimized MXFP8 controls. The first uses the layer’s existing `graph_cast=True` option with parallel packing. The second enables `E32SiTUBackward(reuse_dy=True)` with `graph_cast=False`. Each study checks all six compiled sites. The two schedules use opposite setup and timing orders. Their paired comparisons to concurrent NVFP4 are independent. Use the NVFP4 control in the same file for each gain.

The [opt-in pass](../../../../../rtx/experimental_situ_inductor.py) requires a contiguous CUDA BF16 source of shape 8,192 × 512, an FP32 promotion consumed only by the routed parallel pack and the conversion back to BF16, and a single shared dual pack reading that conversion. The [registered packer](../../../../../rtx/experimental_situ_moe.py) accepts both formats. Separate GPU tests replay offset and aligned buffers with shuffled routing, signed zeros and standard deviations from 0 through 10¹², comparing all four returned buffers byte for byte.

Run with `i` set to the board index and `b` set to a new directory alongside this one. The report uses the original [product controls](../products/README.md).

```bash
export CUDA_VISIBLE_DEVICES="$i"
python -P -m benchmarks.e32_backward_overlap "$i" "$b/egrad$i.json" nv nv_side_count nv_side_reuse_count nv_side_down_count nv_side_gate_count
python -P -m benchmarks.e32_backward_overlap "$i" "$b/ecast$i.json" mx nv mx_side_count nv_side_count nv_side_cast_count --reverse
python -P -m benchmarks.e32_backward_overlap "$i" "$b/edirect$i.json" mx nv mx_side_count nv_side_count nv_side_direct_count
```

After both boards finish, run `python -P -m benchmarks.report_e32_backward_overlap "$b"`.
