# Publishing AdamW weight scales in one thread block

The new writer improved isolated E32 AdamW updates by **1.08–2.13% over fresh NVFP4 packing** on the two HOME RTX 5090s. All 16 E32 groups beat fresh packing. The [previous writer](../README.md) lost to fresh packing at both sizes. On E64 the new writer gained 3.89–3.92% over fresh packing, with no consistent gain over the previous writer.

## H128 experts

Each ratio is the median of four paired group ratios on one card. The first three use a full MXFP8 control with all six expert GEMMs in MXFP8. The last two compare complete updates with fresh directional NVFP4 and the previous delayed AdamW writer. The final column shows pooled medians for just the optimizer stage. E32 uses D512 and top four. E64 uses D1024 and top eight.

| Experts | Tokens | GPU | Forward / MX | Backward / MX | Update / MX | Update / fresh NV | Update / previous | AdamW previous → new, µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4,096 | 0 | 1.4676× | 1.0108× | 1.0689× | 1.0166× | 1.0528× | 133.27 → 120.88 |
| 32 | 4,096 | 1 | 1.4954× | 1.0039× | 1.0680× | 1.0108× | 1.0465× | 131.73 → 119.52 |
| 32 | 8,192 | 0 | 1.4450× | 1.2509× | 1.1856× | 1.0184× | 1.0380× | 140.06 → 127.40 |
| 32 | 8,192 | 1 | 1.4597× | 1.2525× | 1.1821× | 1.0213× | 1.0134× | 133.65 → 128.12 |
| 64 | 4,096 | 0 | 1.9647× | 1.8695× | 1.3306× | 1.0389× | 1.0003× | 504.11 → 504.12 |
| 64 | 4,096 | 1 | 1.9788× | 1.8958× | 1.3324× | 1.0392× | 0.9961× | 502.63 → 504.82 |

Every forward group cleared 1.35×. E64 cleared 1.35× in all eight backward groups. E32 missed in all 16. Compared with fresh NVFP4, E32 backward gained 0.68–0.83% on GPU 0 and lost 1.11–1.56% in throughput on GPU 1. Both paths have the weight operands ready before backward. The [remaining gradient and activation preparation](../../README.md) depends on the current batch. The [follow-up E32 profile](backward/README.md) isolates that cost and measures the effect of two-stream scheduling.

## What changed

The [CuTe writer](../../../../../../benchmarks/situ_adam_finish.py) keeps the previous peak in the last word of the warp summary buffer. AdamW uses that peak divided by 768 for the two independent directional fits. One thread block per bank then reduces the new peaks, publishes the scale used for this update, saves the next peak and records range violations. The BF16 rounding step, FP32 masters and moments are unchanged.

The [CUDA checks](../../../../../../tests/test_situ_adam_finish.py) cover both matrix orientations, changed gradients, graph replay and persistent range flags. Each measured case checked the two delayed writers against a separate encoder on changing inputs. They matched exactly after every group. Fresh and delayed scales can round differently.

The [driver](../../../../../../benchmarks/compare_situ_adam_finish.py) uses preassigned routes, clipping and changing AdamW updates. Router decisions, the shared branch, per-step host recovery and other layers are excluded. Range flags were checked after each group. Keep these results separate from the dynamic scorecard and the [E128 decoder](../../restart/README.md).

[Protocol](protocol.md) · [All group ratios and percentiles](timing.csv) · [Report checks](../../../../../../benchmarks/report_situ_adam_finish.py)

## Reproduction

Use the [E128 environment](../../README.md). Each group rotates and reverses the three controls within A slots. All comparisons share the compact writer's B slots. GPU 1 reverses the order. Each arm has 16 observations of six updates, with a 256 MiB sweep outside the events and four seconds between groups.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_adam_finish "$out" &
first=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_adam_finish "$out" --reverse &
second=$!
wait "$first" && wait "$second" || exit 1
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_adam_finish "$out"
```
