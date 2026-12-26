# Trained prefill with integrated packing options

The [experiment](../../../../benchmarks/qualify_trained_prefill.py) compares frozen NVFP4, packed MXFP8 and BF16 on the same restored weights and validation windows for each row. Both low-precision arms pack hidden projections and SiTU weights. The [dense MXFP8 control](../../../../benchmarks/dense_prefill_mx.py) includes the MLP. Earlier studies sometimes shared the same NVFP4 MLP between arms. The NVFP4 session allows both inline SiTU and shared input tuning. These results measure the integrated path. They cannot attribute speedups to individual options.

## Compiled prefill speed relative to packed MXFP8

| Checkpoint and raw replay | 1 × 128 | 1 × 512 | 8 × 512 | 16 × 512 | 16 × 512 loss change | Accuracy change, pp |
|---|---:|---:|---:|---:|---:|---:|
| [E128 AdamW, GPU 0](e128a0.timed.json) | 1.082× | 1.093× | 1.147× | 1.137× | +0.00155 | −0.038 |
| [E128 Muon, GPU 1](e128a1.timed.json) | 1.060× | 1.078× | 1.126× | 1.126× | +0.00214 | −0.057 |
| [Dense Muon, GPU 1](densea1.timed.json) | 1.295× | 1.273× | 1.312× | 1.365× | +0.00558 | −0.148 |

The E128 checkpoints use 165.6M parameters, seed 711, step 3,000. The dense checkpoint uses 18.23M, seed 712, step 2,800. Board and optimizer differ between E128 runs. Avoid attributing timing differences to the optimizer. One dense seed on one board limits generalization. Loss increased and accuracy fell against MXFP8 in every cell. This measures prefill on existing checkpoints. It provides no decode or training convergence evidence.

The [paired results](paired.csv) include both controls, µs per replay, p50/p95/p99, group extrema, targets and quality deltas. Ratios use the median of four groups with 4 s gaps. Each group follows ABBABAAB or BAABABBA, with order reversed on GPU 1. There are 16 samples per arm, so tails are descriptive. Each sample cycles through 16 GPU input copies and CUDA graph replays. Dense 8K repeats eight distinct windows twice. Replay logits matched fullgraph compiled execution on the changing inputs before and after timing. Eager logits were checked separately across process restarts. Validation scores cover 524,288 E128 or 65,536 dense targets at length 512, one quarter of those counts at length 128.

## Startup cost

| Cold record | Model MiB NV / MX / BF16 | NV snapshot s | NV first calls s, cold / restart |
|---|---:|---:|---:|
| [E128 AdamW](e128a0.cold.json) | 89.92 / 163.75 / 316.33 | 1.158 | 80.45 / 23.09 |
| [E128 Muon](e128a1.cold.json) | 89.92 / 163.75 / 316.33 | 1.094 | 70.70 / 13.91 |
| [Dense Muon](densea1.cold.json) | 10.73 / 18.82 / 35.53 | 0.007 | 35.73 / 6.37 |

First-call times sum one eager call per shape in increasing order, excluding snapshot preparation, process startup, checkpoint verification and subsequent fullgraph compilation. Model sizes exclude runtime workspace. Raw records include incremental warm-call allocations. A fresh process restored identical plans and eager hashes with unchanged tuning journals. Runtime initialization remains material.

Regenerate the table data with `python -m benchmarks.report_qualified_prefill docs/nvfp4_goal/trained_inference/integrated`. Live reruns require the local checkpoints, a fresh cache directory and the original board. Invoke `python -m benchmarks.qualify_trained_prefill e128 0 "$snapshot" "$cache" cold.json` followed in a fresh process by the same command with `timed.json --reload cold.json` as the final arguments. Use `e128 1` for Muon and `dense 1` with the dense snapshot directory.
