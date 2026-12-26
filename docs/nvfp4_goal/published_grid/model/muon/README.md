# Five-step CuTe Muon for H128 experts

Changing the expert solver from batched PyTorch to CuTe improved **complete NVFP4 training by 20.3% on E64 and 29.4% on E128**. Both arms use the faster router and current optimizer summaries from the [decoder study](../README.md). This is an optimizer gain. The precision comparison below gives MXFP8 the same solver.

[All timing distributions](timings.csv) · [CuTe solver](../../../../../benchmarks/situ_h128_muon.py) · [Decoder benchmark](../../../../../benchmarks/compare_situ_h128_muon.py) · [Audit](../../../../../benchmarks/report_situ_h128_muon.py)

## Holding NVFP4 fixed

| Model | Local tokens | Median update ms PyTorch → CuTe | Targets/s PyTorch → CuTe | Speed | Weakest group | Clip and update ms PyTorch → CuTe |
|---|---:|---:|---:|---:|---:|---:|
| [124M E64 D1024 top-8](hmuon64batched.json) | 4,096 | 16.159 → 13.423 | 253,475 → 305,145 | **1.203×** | 1.194× | 9.61 → 6.84 |
| [166M E128 D768 top-4](hmuon128batched.json) | 8,192 | 22.948 → 17.721 | 356,978 → 462,284 | **1.294×** | 1.288× | 13.01 → 7.76 |

All training metrics agreed exactly at every update. At steps 12, 140, 268, 396 and 524 the benchmark required identical weights, FP32 masters, optimizer state, RNG and validation metrics. It checked the live summaries against fresh reductions. The comparison uses the batched PyTorch BF16 reference, whose rounding can differ from individual Torch Muon calls. The forward and backward medians barely changed. Clipping and optimizer timing comes from a separate annotated capture.

## Physical matrix layout

Muon still applies five Newton–Schulz iterations with Nesterov momentum. Each gate and up projection is a separate 128 × D matrix. The down weight stays D × 128 throughout. The solver uses the same per-matrix Torch norm and BF16 rounding as the reference. The CuTe kernels compute three 64 × 64 blocks in the lower triangle of the Gram matrix, mirror the off-diagonal block and apply the same symmetry to its polynomial. The fifth update writes the master, the BF16 model and optionally its 128-element maxima directly. No physical transpose is required.

### Isolated schedule screen

| Physical bank | Batched PyTorch ms | CuTe with separate write ms | CuTe with fused write ms | Selected K32 ms |
|---|---:|---:|---:|---:|
| [E64 gate/up](h128probe1.json) | 0.868 | 0.514 | 0.476 | 0.473 |
| E64 down | 0.572 | 0.274 | 0.247 | 0.245 |
| [E128 gate/up](h128probe0.json) | 1.496 | 0.804 | 0.760 | 0.757 |
| E128 down | 0.884 | 0.400 | 0.373 | 0.370 |

The screen includes momentum, normalization, five iterations and writeback with maxima. Each of 11 CuTe schedules matched the reference after three updates. Times are medians of eight short intervals of 12 replays, alternating schedule order. The middle columns isolate fusion at Gram K64. One K32 schedule was within 1% of the fastest median on every bank. The model benchmark uses that schedule throughout. This screen informs selection and does not replace the interleaved comparisons.

## Same CuTe optimizer in both precisions

The [earlier decoder experiment](../README.md) defines both precision arms. QKV, O, routed and shared SiTU use the named format in both directions. Attention is BF16 in both arms. The faster router uses cached Sinkhorn columns and wide quota selection throughout.

| Model | Targets/s MX → NV | NV/MX | Weakest group | Resident MiB MX → NV | Held-out loss MX → NV | Accuracy MX → NV |
|---|---:|---:|---:|---:|---:|---:|
| [E64](hmuon64mx.json) | 281,719 → 305,069 | 1.082× | 1.081× | 1,596 → 1,441 | 1.15978 → 1.17459 | 65.07 → 64.39% |
| [E128](hmuon128mx.json) | 428,464 → 461,564 | 1.076× | 1.059× | 2,169 → 1,942 | 0.99117 → 1.00924 | 69.46 → 69.03% |

**Both precision comparisons miss the 1.30× goal.** Each format reproduced all 524 training losses, accuracies and gradient norms and five native validation results from its own earlier PyTorch run. The comparison between formats favors MXFP8 on fixed-data loss for seed 711. The [3,000-step follow-up](../learning/README.md) tests equal data and equal GPU time across three seeds with both optimizers.

| Model | Forward ms MX → NV | Backward ms MX → NV | Clip and update ms MX → NV | F+B speedup |
|---|---:|---:|---:|---:|
| E64 | 3.37 → 2.96 | 4.86 → 4.14 | 6.84 → 6.84 | 1.159× |
| E128 | 5.01 → 4.58 | 6.84 → 5.93 | 7.79 → 7.76 | 1.128× |

The phase medians exclude input copying and come from 16 additional instrumented updates. The forward and backward ratios use sums of those medians. Even removing all optimizer time from both formats would leave the model well short of 1.30× with the measured forward and backward costs. Future precision work needs to improve those phases.

## Measurement and reproduction

These are warm CUDA Graph measurements on the two HOME RTX 5090s with Torch 2.15.0+cu132 and CuTe DSL 4.9. Each four-layer model runs on one GPU. Both arms start from the same weights, token order and RNG seed. After 12 setup updates each arm contributes 16 intervals of 32 training steps. Four timing groups run ABBABAAB, BAABABBA, BAABABBA and ABBABAAB, with four-second gaps. GPU 1 reverses the labels. Speed is the reciprocal median of the group candidate/control time ratios. Throughput uses each arm's median latency. Percentiles refer to interval means. Resident storage is the incremental allocated memory after warmup, sensitive to capture order. Startup and validation times are excluded.

Run from the repository root with the same local TinyStories byte file as the [parent experiment](../README.md). Run the report with no argument to audit this archive. The solver remains an explicit benchmark option. It does not change public optimizer choices or the original H256 geometry.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
for gpu in 0 1; do
    export CUDA_VISIBLE_DEVICES=$gpu
    width=768
    e=128
    rev=()
    if [[ $gpu == 1 ]]; then width=1024; e=64; rev=(--reverse); fi
    python -m benchmarks.probe_situ_h128_muon "$out/h128probe$gpu.json" "$width"
    for ctrl in batched mx; do
        python -m benchmarks.compare_situ_h128_muon "$out/hmuon$e$ctrl.json" --experts "$e" --control "$ctrl" "${rev[@]}"
    done
done
python -m benchmarks.report_situ_h128_muon "$out"
python -m pytest -q tests/test_situ_h128_muon.py tests/test_situ_published_model.py tests/test_sparse_muon_tune.py tests/test_sparse_muon_full.py tests/test_sparse_muon_sym.py tests/test_sparse_muon_pair.py tests/test_sparse_muon_gram.py tests/test_situ_published_grid.py
```
