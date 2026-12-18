# Combining long backward with the output projection

18 December 2026 · RTX 5090 · Torch 2.14.1+cu132 · [Raw observations](composed.json.gz)

The tuner could combine QKV and decode MXFP8 O once, or use the long
backward order. With both optimizations active the best gains came at
8K. Mixed images were slower. Keep the existing candidates.

For bidirectional D64 training with a KV bound of at least 2,048, the
[selector](../attention_autotuning/plans.md) now admits the local dK/dV order
and up to one additional trial. It uses the eligible combination of combined
QKV (KV only for cross-attention) and restoring O once. Restoring requires
native MXFP8 output, trainable output weights, BF16 projection backward and
two bytes of scratch per O element at bucket capacity. For these measurements
that is 16 MiB. Default storage, precision and trial budgets are unchanged.

## Paired results

Both arms include projections, Q/K normalization, RoPE, gain, attention
and all gradients. Both use row-scaled MXFP8 O, combined projections and
one BF16 restore. Only B finishes local dV and dK before forming dQ.
All inputs contain 16,384 tokens, eight heads and width 512.

| Training workload | A ms | B ms | Paired speedup |
|---|---:|---:|---:|
| 16 mixed images, lengths 256–2,304 | 1.221 | 1.235 | 0.990× |
| 8 × 2,048 | 1.477 | 1.439 | 1.025× |
| 4 × 4,096 | 2.340 | 2.273 | 1.030× |
| 2 × 8,192 | 4.143 | 3.956 | 1.044× |
| Four compiled blocks, 4 × 4,096 | 11.999 | 11.787 | 1.019× |

Each row used one GPU and CUDA graph replay. Order was ABBABAAB, BAABABBA,
BAABABBA, ABBABAAB with four seconds between groups. Times are pooled
medians over 16 observations per arm. Attention uses three replays per
observation and median paired A/B. The stack uses one replay and reciprocal
median group B/A. It includes checkpointed projection inputs, fused residuals
and prequantized MXFP8 MLPs with saved MXFP8 gates. No optimizer step.
Attention relative L2 was below 0.04% across outputs and gradients.
Stack outputs matched exactly. The largest stack gradient difference was
2.31%, within the observed replay variation on changed inputs (2.54%).

## Profiling and rejected changes

In a separate 4K combined QKV profile with BF16 O, Nsight Systems attributed
57.9% of GPU kernel time to packed backward. Nsight Compute measured 253
registers per thread, 15.7% active warps, 30.7% active tensor pipe cycles,
5.4% DRAM throughput and a 96.9% L2 hit rate. Reductions accounted for
67.1M of 105.8M L2 sectors. The local order kept the same reduction count
and lifted tensor activity to 31.8%. DRAM byte counters were unavailable.
Timing evidence above comes from independent unprofiled runs.

Screening smaller KV tiles, four warps, staggered query starts, unrolling,
transposed dQ and vector FP32 atomics found no repeatable improvement over
the existing local order worth promoting. All accepted plans retain FP32 dQ.

## Reproduce the four-block comparison

```sh
python -m benchmarks.profile_transformer_stack --pack long --depth 4 \
  --output-storage mxfp8 --attention-plan combined_restore_o \
  --candidate-plan combined_restore_local_dkv --compare attention \
  --prequant --fuse-residual --checkpoint-projection --output block.json
```

For a single sublayer replace the last line with
`--attention-only --output layer.json` and select `images`, `mid`, `long`
or `outlier`. The public stack runner uses the one-replay estimator for
both modes. The archive retains the individual three-replay observations.
