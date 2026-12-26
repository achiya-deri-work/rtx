# Retuning the fused dense training path

The [ordered embedding and fused QKV follow-up](update/README.md) reaches 1.308× at 16K and 1.325× at 32K on complete updates. At 8K, ordered embedding alone leads at 1.216×.

[D512 training with both optimizers](update/learning/README.md) · [D512 by direction and batch size](directions.md) · [D1024 learning at measured budgets](learning/README.md) · [Training measurements](steps.csv) · [Selected schedules](choices.csv) · [All trials](trials/) · [Earlier fused results](../situ_norm/README.md)

The [D512 extension](directions.md) reaches 1.233× at 16K and 1.234× at 32K with Muon. The [SiTU backward follow-up](adjoint/README.md) raises those results to 1.267× and 1.266×. The D1024 decoder clears 1.30× NVFP4 over MXFP8 on both 5090s at 32K with Muon and 16K with AdamW. The tuning runs use the experimental decoder. Package defaults are unchanged.

## Complete updates

Each entry includes both prenorms, QK normalization, FP32 RoPE tables, causal BF16 SDPA, SiTU, loss, backward, clipping, optimizer and BF16 refresh from FP32 masters. The indicated precision covers QKV, output, gate/up and down linears in **both directions**. Each Muon row uses the same tuned solver in both formats. AdamW uses the Torch fused implementation. See the [recipe](../protocol.md) and [prenorm implementation](../situ_norm/protocol.md).

| Width, targets, optimizer | GPU | MXFP8 ms | NVFP4 ms | MXFP8 → NVFP4 targets/s | Speed | Worst group |
|---|---:|---:|---:|---:|---:|---:|
| [512, 8,192, Muon](lt/d512-m8-1.json) | 1 | 20.06 | 16.73 | 408,363 → 489,768 | 1.199× | 1.199× |
| [512, 16,384, Muon](lt/d512-m16-1.json) | 1 | 33.62 | 27.26 | 487,382 → 601,119 | 1.233× | 1.233× |
| [512, 32,768, Muon](lt/d512-m32-0.json) | 0 | 65.97 | 53.50 | 496,702 → 612,510 | 1.234× | 1.232× |
| [1024, 16,384, AdamW](model/d1024-a16-0.json) | 0 | 42.13 | 30.57 | 388,849 → 536,009 | 1.378× | 1.374× |
| [1024, 16,384, AdamW](model/d1024-a16-1.json) | 1 | 40.66 | 29.57 | 402,971 → 554,045 | 1.374× | 1.372× |
| [1024, 32,768, Muon](lt/d1024-m32-0.json) | 0 | 96.58 | 72.93 | 339,300 → 449,295 | 1.324× | 1.323× |
| [1024, 32,768, Muon](lt/d1024-m32-1.json) | 1 | 92.79 | 70.56 | 353,123 → 464,399 | 1.316× | 1.315× |

Each run covers five setup and 48 timed updates per format. The decoder and loss use fullgraph Inductor with AOT backward. The complete update uses CUDA Graph replay. Each timing sample averages three steps on fresh data. Four interleaved groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. A is MXFP8 on GPU 0 and NVFP4 on GPU 1. Speed is the median of the four ratios of group medians. Require every group to clear 1.30×. The CSV includes median, p95 and p99 over 16 samples per format. GPU 0 uses seed 713 and GPU 1 uses 714. GPU and seed effects are confounded.

## What changed

The previous plan used four QKV, four O and three SiTU candidates per precision before fusing prenorm. This search starts from each previous winner. It tests 32 plans per family per precision, plus 25 QK normalization and RoPE combinations shared across precisions. The 217 trials per case took 53–87 seconds summed across the seven searches, excluding process setup, model compilation and Muon. Across seven cases 26 of 49 selections changed. Every winning challenger beat the current plan in all eight confirmation rounds.

| Case | Shared QK norm and RoPE | NV QKV | NV O | NV SiTU | MX QKV | MX O | MX SiTU |
|---|---:|---:|---:|---:|---:|---:|---:|
| D512 8K GPU 1 | +22.36% | +1.57% | +2.45% | +1.40% | +0.68% | kept | +0.91% |
| D512 16K GPU 1 | +5.63% | +0.76% | +1.12% | kept | kept | kept | kept |
| D512 32K GPU 0 | +6.29% | kept | +1.97% | +0.54% | kept | kept | kept |
| D1024 16K GPU 0 | +6.27% | +0.52% | +6.07% | +1.50% | kept | kept | kept |
| D1024 16K GPU 1 | +6.02% | +0.56% | +5.28% | +1.42% | kept | kept | kept |
| D1024 32K GPU 0 | +6.61% | kept | +4.07% | +1.12% | kept | kept | kept |
| D1024 32K GPU 1 | +6.51% | kept | +4.86% | +1.10% | kept | kept | kept |

These are isolated forward-plus-backward throughput gains. All seven selected 16 rows per warp in the QK backward pass, up from eight. Both D1024 32K searches chose K256 for the NVFP4 output projection and input gradient, the plain weight-gradient kernel and dW first. The two devices chose different SiTU plans. Retain the board-specific records for replay.

The [Muon experiments](lt/) considered up to 12 cuBLASLt algorithms per product for Gram, polynomial and application in four matrix groups. Each candidate had to match the Torch reference exactly and use zero workspace. All 20 group selections across the five runs passed ten direction checks and the 1.5% time reduction requirement. Compared with the [same layer schedules and original solver](model/), all logged metrics and final model, master and optimizer hashes matched over 53 updates. D512 NVFP4 moved from 19.10 to 16.73 ms. D1024 NVFP4 moved from 73.78 to 72.93 ms and from 71.42 to 70.56 ms. These solver comparisons use separate timing runs.

## Layer tuning in isolation

These pairs hold the optimizer implementation fixed and compare two complete training graphs of the same precision. Each pair uses the original solver and the same four-group timing pattern. GPU 0 runs both D1024 cases and GPU 1 runs D512. The two timing columns show milliseconds before and after retuning.

| Workload | MXFP8 ms | Gain | NVFP4 ms | Gain |
|---|---:|---:|---:|---:|
| D512 8K Muon | [22.49 → 22.41](paired/d512-m8-1-mx.json) | +0.34% | [19.26 → 19.11](paired/d512-m8-1-nv.json) | +0.84% |
| D1024 16K AdamW | [42.36 → 42.24](paired/d1024-a16-0-mx.json) | +0.41% | [30.59 → 30.37](paired/d1024-a16-0-nv.json) | +0.76% |
| D1024 32K Muon | [97.82 → 97.72](paired/d1024-m32-0-mx.json) | +0.11% | [73.96 → 73.47](paired/d1024-m32-0-nv.json) | +0.73% |

All six pairs reproduced all 53 loss, accuracy and gradient norm records and the final BF16 parameters exactly. Some FP32 state differed. The largest absolute changes were 1.19e-06 in a master weight and 9.4e-09 in an optimizer entry. Changing backward rows changes the QK affine gradient reduction order. Treat sub-percent gains as specific to these graphs and boards.

## Search protocol

The [search space](../../../../../../../benchmarks/tail_thorough.py) covers GEMM tiles, traversal, swizzles, operand packing, register limits, gradient ordering, SiTU gate implementation and joint transpose tiles where supported. MXFP8 QKV retains the fused vector-quad quantizer. The model's BF16 SDPA, Torch fused AdamW, Inductor-generated operations and fixed arithmetic policies have no search here.

The [tuner](../../../../../../../benchmarks/tune_tail_thorough.py) uses the RTX thorough trial count. Each precision gets 24 initial choices and eight mutations around the top four challengers. Stage timing captures eager forward and gradients in CUDA Graphs. The reference and candidate reset to the same seed immediately before comparison because timing replays overwrite the buffers. Every returned tensor must stay within 0.005 relative L2 and the CUDA random states must agree. All 1,519 completed trials passed. The final three challengers replay on changed data with the reference, rotating and reversing order. Require more than 0.5% median gain and wins in at least six of eight rounds. The isolated checks measured zero relative L2 difference on the tested tensors.

The [model harness](../../../../../../../benchmarks/profile_tail_thorough.py) verifies trial provenance, reconstructs the proposals and winner from raw timings and applies the plans during compilation and capture. The separate [within-format harness](../../../../../../../benchmarks/compare_tail_thorough.py) compares the previous and retuned graphs on the same data stream. Model timing excludes search, compilation, validation and I/O. This experiment measures short training throughput. It does not establish convergence.

## Reproduce

Use the same Torch 2.15 environment and local TinyStories data as the [training study](../protocol.md). Choose the GPU from the last digit of the case. The following example uses GPU 1. For the AdamW case omit the solver command. Use a new output directory for a fresh run.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
speed=docs/nvfp4_goal/tail/precision/batch/speed
case_name=d512-m8-1
ref="$speed/$case_name.json"
dest="results/thorough/$case_name"
python -m benchmarks.tune_tail_thorough "$ref" "$dest/trials"
python -m benchmarks.profile_tail_thorough "$ref" "$dest/trials" "$dest/model.json"
python -m benchmarks.profile_tail_thorough "$ref" "$dest/trials" "$dest/lt.json" --solver-control "$dest/model.json"
for mode in mx nv
do
  python -m benchmarks.compare_tail_thorough "$ref" "$dest/trials" "$dest/$mode.json" "$mode"
done
```

Run `python -m benchmarks.report_tail_thorough` to verify the archived records and regenerate both CSV files. The search rejects mismatched sources, reference hashes, device identities and Torch versions. Use separate processes for different recipes because dispatch overrides are process-wide.
