# Fusing proposal selection for 32 experts

At 8,192 tokens, generating the four candidate destinations in one kernel improved complete E32 training updates by 0.98–1.48%. Both formats benefit. The relative NVFP4 speed changed by less than 0.002× with either optimizer.

| Optimizer | Precision | Forward ms, split → fused | Update ms, split → fused | Paired gain | Groups won |
|---|---|---:|---:|---:|---:|
| AdamW | MXFP8 | 3.416 → 3.285 | 10.232 → 10.089 | 1.43% | 4/4 |
| AdamW | NVFP4 | 3.087 → 2.945 | 8.858 → 8.728 | 1.48% | 3/4 |
| Muon + AdamW | MXFP8 | 3.312 → 3.172 | 11.823 → 11.705 | 0.98% | 4/4 |
| Muon + AdamW | NVFP4 | 3.086 → 2.955 | 10.632 → 10.515 | 1.23% | 4/4 |

NVFP4 reached 1.155× MXFP8 with AdamW and 1.113× with Muon plus AdamW. The first AdamW NVFP4 group regressed 0.55%. At the new MXFP8 medians NVFP4 still needs to save about 0.97 ms and 1.51 ms respectively to reach 1.30×. Prioritize work specific to the NVFP4 path for that target.

## What changed

The [warp selector](../../../../../rtx/kernels/routing_topk.py) can now use one warp stripe for 16–32 experts. Each lane masks experts already held by the token and experts with no remaining deficit. The warp retains the existing 16-way radix partition and sort so tied proposals have the same order. It writes just the first four proposals. Replacing the 16-way selection with an ordinary top four could reorder ties. Source ranking, quota enforcement and late repair from round 16 onward stay unchanged.

The experiment opts in at [plan construction](../../../../../rtx/_routing_hard.py) with independent owners for every arm. The public router, autotuning candidates and inference defaults stay unchanged. The [kernel tests](../../../../../tests/test_sparse_stack_kernels.py) cover masked, tied and uneven-width cases and the phase transition. The benchmark keeps the [previous training stack](../../../masked_dense/refresh/rounding/README.md) including the same per-sample Sinkhorn, pooled hard balancing and inline stochastic rounding.

All eight arms reproduced all 524 archived training readings and all five validation scores for seed 741. Within each precision the optimizer states and RNG matched exactly at updates 12, 140, 268, 396 and 524. This preserves the existing [difference in loss between formats](../../../masked_penalty.md).

## Profiling

Nsight Systems traced updates 13–24 separately from the timing runs. The number of repair rounds matched on every paired replay. Each early round saved four launches. The span includes gaps from the first conditional check to the last in each layer. Active quota time is a subset of that span. For overlapping kernels we split elapsed time equally.

| Optimizer | Precision | Mean rounds per update | Launches saved | Repair span ms, split → fused | Active quota ms, fused |
|---|---|---:|---:|---:|---:|
| AdamW | MXFP8 | 26.75 | 107.0 | 0.995 → 0.836 | 0.462 |
| AdamW | NVFP4 | 23.67 | 94.7 | 0.880 → 0.739 | 0.402 |
| Muon + AdamW | MXFP8 | 24.75 | 99.0 | 0.884 → 0.744 | 0.404 |
| Muon + AdamW | NVFP4 | 23.75 | 95.0 | 0.848 → 0.714 | 0.385 |

For NVFP4 the two Sinkhorn reduction kernels together took 0.402–0.415 ms across the six layers and both passes. The quota kernels still take about as much. Each repair round still launches ten quota kernels. A shorter quota implementation could benefit both formats.

## Reproduction

[AdamW record](e32repair0.json) · [Muon record](e32repair1.json) · [Update and phase percentiles, setup peak and resident allocation](updates.csv) · [Per-step graph measurements](profile.csv)

Use the [training environment](../../protocol.md) and an empty directory for `b`. Each arm runs 12 warmups and 16 windows of 32 updates. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second pauses and the order reversed on board 1. Update times are medians of window averages. Speed uses the median of the four paired group ratios. Phase times sample each window's last update. Allocator reuse affects incremental setup and resident measurements.

```bash
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_masked_e32_updates 0 "$b/e32repair0.json" --repair
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_masked_e32_updates 1 "$b/e32repair1.json" --repair --grouped
for i in 0 1; do
    for name in newtrace repairtrace; do
        options=()
        if [[ $name == repairtrace ]]; then options+=(--repair); fi
        CUDA_VISIBLE_DEVICES="$i" nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
            --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
            --export=sqlite -o "$b/$name$i" python -P -m benchmarks.trace_e32_current "$i" "${options[@]}"
    done
done
python -P -m benchmarks.report_e32_current --root "$b" --traces "$b" --out "$b"
```

Run `python -P -m benchmarks.report_e32_current` to verify the archived timing records without regenerating Nsight traces.
