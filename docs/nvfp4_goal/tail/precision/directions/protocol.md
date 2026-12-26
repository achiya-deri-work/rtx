# Which direction of the projection changes learning?

Follow the [16-block Muon protocol](../protocol.md) with NVFP4 SiTU gate, up and down in both passes. Keep both prenorms and QK norm, FP32 RoPE, BF16 attention and all other choices fixed. Change QKV and O together across all 16 blocks. Use 4/6 forward quantization and the existing direct NVFP4 stochastic backward. MXFP8 uses the same forward schedule 1 and vector-quad dX and dW as before. For each mixed projection retain the original BF16 operands.

Use the existing full projection MXFP8 and NVFP4 controls. First compare the two native mixed implementations and both controls for four paired seeds at 12.288M byte targets. Apply the existing frozen endpoint limits. The initial plan included paired timing. During the first native runs the scope changed to numerics only, so there is no timing pass for these mixed schedules.

Then repeat the two cases with MXFP8 projection backward while reserving the same number of random draws in the same place as the NVFP4 projection backward. This keeps the SiTU stochastic rounding stream aligned with the full NVFP4 run. Verify initial native predictions against the corresponding forward control, random state against the intended stream, and weights, token order, evaluation and device identity. Compare effects on late native and common BF16 validation and endpoint scores. Primary attribution uses the aligned arms. Divide the interaction equally between directions by averaging their contributions in the two possible orders. Use the native comparisons to quantify sensitivity to the stream. Do not equate one successful seed with equivalence. No public defaults change.

## Attention precision on the same trained weights

The training core is always BF16 causal SDPA. In the two aligned MXFP8-backward controls, additionally evaluate a 2 × 2 crossing of MXFP8 or NVFP4 forward projections and BF16 or RTX MXFP8 attention on the same weights at each of the final five observations. Hold the SiTU arithmetic and the evaluation targets fixed. Supply post-normalization, post-RoPE BF16 Q and K and BF16 V to the public packed training attention operator. Pack the eight independent 512-token sequences with offsets 0, 512, …, 4,096 and use the default causal CuTe path without K gain. QK and PV use MXFP8 blocks. Restore the original precision after every observation and require identical native scores, unchanged CUDA RNG and a fresh eager check against replay for each precision. These extra evaluations do not train attention backward.

The two forward products are changed together across the 16 blocks. Compare core effects under both projection choices. Report the difference of those effects as an interaction. A step is a repeated observation on the same weights and training history, so the replication unit remains the initialization seed.

## Reproduce

Start after the native control runs in the [original protocol](../protocol.md). The files in this directory can be regenerated from the archived results without CUDA by running the final command. For fresh runs use the same root option as the controls. Alternate arm order across the two boards and seeds.

```bash
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
for worker in tail_directions tail_core_readout; do
  CUDA_VISIBLE_DEVICES=0 python -m "benchmarks.$worker" --shard 0 &
  a=$!
  CUDA_VISIBLE_DEVICES=1 python -m "benchmarks.$worker" --shard 1 &
  b=$!
  wait "$a" && wait "$b" || exit 1
done
python -m benchmarks.report_tail_directions
```

## Trained gradient measurements

At the end of each of the eight aligned control runs with MXFP8 projection backward, collect the inputs and loss derivatives at QKV and O using the common BF16 evaluation on the first four held-out batches. For every projection in all 16 layers, compute dX and dW with those same inputs, BF16 weights and incoming derivatives under BF16, MXFP8 and NVFP4. Use the original backward schedules and a separate fixed diagnostic RNG stream. Compare both dX products and all four logical dW products against BF16. Keep activation gradients for QKV combined because its dX includes all three branches.

Report relative RMS error, cosine and gain using pooled squared norms, inner products and error powers across layers. Compare the four 4,096-target dW products pooled separately with the FP32 sum of those four gradients. This tests accumulation across microbatches. It does not change the training batch or measure a single larger kernel. The gradients are before clipping or Muon. Preserve final weights and training RNG.

## Final O backward intervention

This follow-up was chosen after inspecting the native runs. The last block's attention branch had higher RMS with NVFP4 projection backward. Verify whether changing the last O backward explains this and improves learning. Compare against the full NVFP4 control on all four seeds. Replace only dX and dW of the last O projection with MXFP8, retaining the NVFP4 forward and the matching random draw budget. Require the identical entire initial evaluation, initial weights, stream, held-out targets and final random state.

Measure the branch output immediately before its residual add, using the same first held-out batch and five late observations. The primary learning metric remains mean late loss. Also report common BF16, accuracy, raw endpoint, clipping and the fraction of the observed branch RMS change recovered. If restoring the magnitude does not restore quality, do not use RMS alone as an optimization target. This is an exploratory check using the same seeds used to identify the anomaly.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_final_output --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_final_output --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.report_tail_output
```
