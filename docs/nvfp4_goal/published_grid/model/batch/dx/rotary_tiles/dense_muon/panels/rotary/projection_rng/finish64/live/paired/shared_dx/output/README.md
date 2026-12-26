# Combining routed SiTU, the shared expert and the residual

[Matched E128 reductions and logging](matched/README.md) improved the MXFP8 control by 1.67–1.68%. With both paths fused, NVFP4 reached 1.350× for AdamW and 1.315× for Muon during training. Including MXFP8 validation every 100 updates and local logging, the ratios were 1.326× and 1.294×. Use these results for the current comparison. The earlier 1.347× and 1.312× wall ratios below used the original MXFP8 reduction.

[Step samples summarized by phase](steps.csv) · [Validation and logging](timing.csv) · [Overhead](overhead.csv) · [Previous dX fusion](../README.md)

**The 32K E128 decoder reached 1.347× full MXFP8 throughput with AdamW and 1.312× with Muon through validation and logging.** All eight groups cleared 1.30×. The compiler rewrite remains experimental.

## Training steps

The four-block decoder has 165,584,904 parameters, D768, 128 routed H128 experts, top four and a shared H512 expert. Each update consumes 64 sequences of length 512. QKV and O, shared and routed SiTU use the stated training precision in both directions. Attention itself stays causal BF16. The NVFP4 control includes the prior shared dX fusion and uses ordinary weight stores. MXFP8 uses the existing saved-activation implementation. The new forward fusion is specific to the NVFP4 projection panels in this graph.

| HOME RTX 5090 | NVFP4 forward ms | NVFP4 update ms | Update gain | Full MXFP8 update ms | New NVFP4 update ms | NVFP4 / MXFP8 |
|---|---:|---:|---:|---:|---:|---:|
| 0 [AdamW](res0.json) | 10.219 → 9.944 | 27.087 → 26.807 | +1.07% | 36.686 | 26.862 | [1.367×](mx0.json) |
| 1 [Muon](res1.json) | 10.403 → 10.148 | 29.619 → 29.375 | +0.84% | 39.046 | 29.386 | [1.328×](mx1.json) |

Each row has two independent paired comparisons. Both the same-precision gain and the 1.30× training target against MXFP8 held in all eight groups. Times are pooled medians. Speedups use the reciprocal median of four candidate/control ratios. Per-phase CUDA events sample the last update of each block. The full-step clock covers all 32 updates including clipping, optimizer and parameter refresh. Relative to the NVFP4 control, the captured resident allocation rose 4.5 MiB on GPU 0 and 0.5 MiB on GPU 1. Eliminating a temporary did not reduce resident memory here.

## Rounding matters

The [compiler pass](../../../../../../../../../../../../../../../../benchmarks/situ_shared_output.py) targets a specific Torch 2.15 Inductor graph after autograd. The visible graph casts the FP32 weighted sum plus the shared branch to BF16 before adding the residual. In the generated Triton kernel that intermediate conversion stays FP32. The first attempt rounded before the residual and diverged by update 12 for both optimizers. The accepted implementation gives the [CuTe reduction](../../../../../../../../../../../../../../../../rtx/kernels/mxfp8_moe_token_reduce.py) both BF16 inputs and keeps the compiled order.

```python
mixture = weighted_sum_fp32 + shared.float()
next_residual = (residual.float() + mixture).bfloat16()
```

In backward, the existing shared dX fusion still rounds the routed gradient *before* adding the shared gradient. The two paths have distinct semantics. This study keeps the pass out of the default library. Another compiler or eager evaluation could honor the intermediate BF16 boundary. The separate shared-only reduction supports that order. Do not infer numerical equivalence from the FX pattern alone.

One 32,768 × 768 routed result is 96 MiB in FP32. The new reduction eliminates its write and read in each block, or 768 MiB of logical traffic per update. The subsequent normalization now reads a 48 MiB BF16 residual per block. Accounting for those reads gives an estimated net reduction of 576 MiB. These are tensor sizes. DRAM traffic was not measured.

## Validation

The same-precision pairs reproduced seed 711's archived loss, accuracy and gradient norm for all 524 training updates per optimizer. The harness compared optimizer state, refreshed summaries, RNG and validation at steps 12, 140, 268, 396 and 524. The independent MXFP8 comparison matched each precision's own history. All runs use fullgraph compilation, CUDA Graph replay and a GPU-resident byte stream. Each group follows ABBABAAB or its reverse labeling, with four seconds between groups. AdamW uses four values per lane and 32 lanes per token stripe. Muon uses eight and 16. This comparison does not rank those two schedules.

The [focused CUDA tests](../../../../../../../../../../../../../../../../tests/test_situ_shared_output.py) check exact equality to separate weighted reduction plus FP32 additions, padded expert slots, missing routes, changed values under replay, full panels and rejection of invalid fusions.

## Wall time

Seed 711 ran for 1,700 updates per precision and optimizer. The first 100 warm the graphs. Each of the next 16 blocks trains on 3,276,800 targets and evaluates 524,288 targets in MXFP8. The wall clock includes metric readback, validation and flushing one local log line. Ratios are medians of four within-group throughput ratios. Blocks use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps and swapped labels for Muon. Data was GPU resident. Compilation, setup, inter-group pauses, diagnostic scoring, network logging and checkpoints are outside these intervals.

| Optimizer | GPU updates | With readback | With validation and logging | Weakest wall group | MXFP8 → NVFP4 targets/s |
|---|---:|---:|---:|---:|---:|
| [AdamW](live0.json) | 1.37315× | 1.37309× | **1.34651×** | 1.34174× | 844,212 → 1,144,061 |
| [Muon](live1.json) | 1.33513× | 1.33508× | **1.31217×** | 1.30736× | 793,150 → 1,044,790 |

All eight wall groups exceeded 1.30×. Targets per second divide total training targets by summed wall seconds, so their ratios can differ from the median paired estimates. Host time outside GPU training and validation averaged 13.7–14.4 µs per update. Median validation took 202–206 ms per 100 updates. Each arm matched its archived 1,700 training triplets and 17 primary validation results. Replaying these trajectories adds no independent convergence seeds.

## Reproduction

Use the [same TinyStories byte stream, software and precision settings](../../../README.md). GPU 0 runs AdamW and GPU 1 runs Muon. Each output path must be fresh. Run the report command without a folder to verify the archived results.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES="$i"
  opt=adamw
  vec=(--vector 4 --lanes 32)
  if [ "$i" = 1 ]; then opt=muon; vec=(--vector 8 --lanes 16); fi
  python -m benchmarks.compare_situ_shared_output "$opt" "$out/res$i.json" "${vec[@]}"
  python -m benchmarks.compare_situ_shared_output "$opt" "$out/mx$i.json" "${vec[@]}" --mx
  python -m benchmarks.live_situ_shared_output "$opt" "$out/live$i.json"
done
python -m benchmarks.report_situ_shared_output "$out"
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_shared_output.py tests/test_situ_shared_dx.py tests/test_moe_token_reduce.py tests/test_situ_published_grid.py tests/test_projection_expert_panels.py tests/test_nvfp4_dx_order.py
```
