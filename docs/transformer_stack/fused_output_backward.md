# Fused MXFP8 output projection backward

18 December 2026 · RTX 5090 · PyTorch 2.14.1+cu132

Fusion removed the packed image regression relative to [BF16 projection
backward](native_output.md). Its clearest gain was **1.038×** on packed
causal GQA128 with the same traversal. The [study kernels](../../benchmarks/_fused_output_backward.py)
remain experimental. No public precision or scheduling default changes.

## What is reused

The [rescale experiment](output_backward.md) keeps row-scaled E4M3 O
and its E8M0 codes for forward. The fused version keeps those semantics
and changes the following backward operations.

1. Read BF16 dY once to produce feature-scaled dY for dO and token-scaled
   dY for dW. Both use the same row map with zero-padded sequence tails.
   Pack the current model weight in its backward orientation each step.
2. Compute dO with native block-scaled MXFP8 products and FP32 accumulation.
   Round to BF16 in registers, form the sequence-local 32 × 32 dO squares,
   compute FP32 softmax delta from decoded dO and O, and zero FP32 dQ.
   The intermediate BF16 dO never goes to VRAM.
3. While reading O for delta, rescale its decoded values along tokens and
   write them directly into the selected linear dW runner's operand buffer.
   The tuner can also try a separate O pass. Every selected tile reused O.
   The existing CuTe dW kernel and FP32 reduction consume those buffers.

The new kernels avoid a second read of each operand. Separate packed
layouts and conversion work remain. O storage is unchanged at 33 bytes per
32 values. The fused runner's warmed operand and workspace views total
33.3 MiB at width 512 and 33.5 MiB at 1024. Transient allocations include
the new dY and weight packs. The four-block benchmark reported the same
332.5 MiB live and 494.1 MiB transient peak for all three arms, excluding
persistent runner buffers. This study uses a different backward allocation
boundary from the public implementation.

## Full forward and backward

Each pair uses one GPU, identical weights and upstream gradient, combined
QKV, 16,384 tokens and the same row-scaled MXFP8 forward. The control
restores O once and runs BF16 projection backward. Each independently
tuned arm used 16 full-sublayer trials including its seed, the same legal
attention panel choices, a 0.5% same-precision gradient tolerance and
the same 2% promotion threshold. The fused and unfused rescale arms
share the prior linear dW schedule. The compiled stack uses the first
block's tuning choice throughout, checkpointed normalization, fused
residual and the recompute MLP schedule.

Every final measurement uses 16 CUDA graph samples per arm in the orders
ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Times
are medians in ms. Speedup is the reciprocal of the median group latency
ratio. The last column is the largest per-tensor gradient relative L2
difference from the control, on query log gain in each case.

| Packed workload | BF16 backward | Fused MXFP8 | Speedup | Max gradient difference |
|---|---:|---:|---:|---:|
| 16 images, bidi MHA64 | 1.158 | 1.162 | 0.997× | 7.87% |
| 16 images, bidi MHA128 | 3.267 | 3.173 | 1.030× | 10.69% |
| Causal GQA64 | 1.019 | 1.019 | 0.999× | 6.94% |
| Causal GQA128 | 2.426 | 2.294 | 1.059× | 8.36% |
| Causal GQA128, shared long-first traversal | 2.375 | 2.288 | 1.038× | 8.36% |
| Four compiled MHA64 image blocks | 7.636 | 7.622 | 1.004× | 12.45% |

The GQA128 tuner selected long-first only for the fused arm. Use the
shared traversal row to isolate fusion and precision. With eight query
heads the two widths also change the projection width from 512 to 1024.
The larger projection shows a better return on the packing cost. This
experiment cannot isolate head dimension from projection width.

**The MHA128 image and four-block cases failed the 10% cross-precision
gradient screen.** All same-arm replay checks passed. On the four-block
case the unfused rescale arm also exceeded the screen in the earlier
study. These timings are diagnostic.

### Same-precision comparison

| Workload | Unfused rescale | Fused | Speedup |
|---|---:|---:|---:|
| Packed images, MHA64 | 1.210 | 1.160 | 1.040× |
| Packed text, GQA128, shared long-first traversal | 2.374 | 2.292 | 1.038× |
| Four compiled MHA64 image blocks | 7.818 | 7.616 | 1.026× |

The two single-layer comparisons had maximum per-tensor gradient
differences below 0.02%. The compiled stack showed 2.85%, with repeated
cross-arm comparisons reaching 5.12%. The stack includes reductions with
multiple atomic contributors.

Isolated projection backward medians in microseconds include all packing,
dW, delta, and dQ initialization. The fourth column keeps O packing
separate while fusing dO. The final column reuses O in the epilogue.

| Projection | BF16 | Unfused MXFP8 | Separate O pass | Full reuse |
|---|---:|---:|---:|---:|
| 512 × 512 | 91.6 | 150.3 | 95.2 | 92.0 |
| 1024 × 1024 | 335.2 | 324.6 | 260.1 | 246.2 |

Both fused variants matched the unfused dO payload, scale codes, delta,
zeroed dQ and dW byte for byte on these inputs. The [device tests](../../tests/test_output_backward_study.py)
also cover changed weights and packed offsets on replay, empty sequences,
outliers, all tiles and a rectangular 1024-by-512 projection.

## Trained encoder

The [learning harness](../../benchmarks/check_output_learning.py) reset
the same 151M byte encoder and AdamW state before 16 independent batch
probes. Median applied update differences relative to BF16 projection
backward were 1.068% for a control repeat, 1.706% for unfused rescale
and 1.704% for fused rescale.

Two continuations started from the same 3,072-step MXFP8-O checkpoint,
used the next 256 matched windows (4,194,304 positions) at a constant
0.00003 learning rate with 15% masking, and scored the same 314,566
reserved masked targets. Their streams matched by hash. Parameters and
AdamW moments stayed finite at the final check.

| Projection backward | Initial bits | Final bits | Accuracy |
|---|---:|---:|---:|
| BF16 restore | 0.756387 | 0.735253 | 85.037% |
| Fused MXFP8 | 0.756387 | 0.735124 | 85.053% |

This is one short continuation per arm from a shared checkpoint. It
does not establish long-run equivalence or an accuracy advantage.

## Reproduce

[Raw data](fused_output_backward.json.gz) include linear configurations,
trial records, graph replay variation, gradient screens, timings, update
probes and training histories. Use separate result directories per pair.
Reuse the archived tune files to fix the decomposed linear schedule or
start with an empty directory to run the linear tuner. The stack needs
the [MLP schedule](saved_mlp.md#reproduce), and the continuation needs
the [original checkpoint and byte corpus](native_output.md#reproduce).

```bash
python -m benchmarks.bench_output_backward --output images --matched --modes fused
python -m benchmarks.bench_output_backward --output wide --matched --modes fused --d 128
python -m benchmarks.bench_output_backward --output text --matched --modes fused --pack text --d 128 --kv 2 --causal
python -m benchmarks.bench_output_backward --output narrow --matched --modes fused --pack text --d 64 --kv 2 --causal
python -m benchmarks.bench_output_backward --output control --shared-long-first --modes fused --pack text --d 128 --kv 2 --causal
python -m benchmarks.bench_output_backward --output stack --matched --modes fused --mlp saved-mlp-schedules/recompute.json
python -m benchmarks.profile_output_backward --output images
python -m benchmarks.check_output_learning --output encoder --checkpoint training/output/last.pt --probe 16 --candidates rescale fused
python -m benchmarks.check_output_learning --output encoder --checkpoint training/output/last.pt --steps 256 --candidates fused
```

For the same-precision pairs, add `--baseline rescale` to the image,
stack and shared-traversal commands and choose fresh output directories.
