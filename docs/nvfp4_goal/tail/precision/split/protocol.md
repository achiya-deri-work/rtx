# Isolating QKV and O

Follow the [matched 16-block experiment](../protocol.md). Hold SiTU at NVFP4. Use the two existing corners with projections in full MXFP8 or full NVFP4. Cross QKV and O in all 16 blocks, changing both forward and backward together. Preserve fused QKV storage and separate Muon updates for Q, K and V. Use the original 4/6 recipe, QK norm, FP32 RoPE, BF16 attention, RMS prenorm and BF16 residuals throughout.

Primary contrast is the change in mean held-out loss over steps 2,600–3,000 relative to the same SiTU with MXFP8 projections. Check each seed, endpoint and common BF16 readout. Do not expand the frozen four-MXFP8-seed margins. Compare each new schedule against full MXFP8 in the original interleaving with the same board assignments, six steps per observation and four-second gaps. Report the 2% complete update screening threshold separately from per-projection kernel goals. Use same-board MXFP8 times for equal-time estimates and distinguish inferred comparisons from direct pairs. The stronger mixed candidate should recover most of the full NVFP4 throughput improvement at a smaller late loss cost. This remains exploratory.

Start from the same directory with verified control files, after the four-way precision study. Alternate recipe order on each board across seeds. On the timing pass use the first seed on each board, reversing the recipe order and label assignment on GPU 1.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
for worker in tail_projection_split profile_tail_split; do
  CUDA_VISIBLE_DEVICES=0 python -m "benchmarks.$worker" --shard 0 &
  a=$!
  CUDA_VISIBLE_DEVICES=1 python -m "benchmarks.$worker" --shard 1 &
  b=$!
  wait "$a" && wait "$b" || exit 1
done
python -m benchmarks.report_tail_split
```

## Fixed-weight diagnostic

Only after both paired measurements on a board, continue the trained full MXFP8 reference and both split models from their verified state at update 518. Use one seed per board. At each of the last five evaluations, leave SiTU in the precision used for training. Independently select MXFP8 or NVFP4 for QK, V and O across all 16 layers, holding the same weights, inputs and attention implementation. Read the appropriate channels from two complete QKV products when the QK and V precisions differ. This deliberately expensive readout isolates the numerical intervention. It is excluded from speed measurements.

Check each evaluation graph against eager evaluation. Require the exact original native validation values, final weight digest, RNG digest and optimizer step count. Measure each change to NVFP4 relative to all-MXFP8 projections on those same weights. Also average the change over the four settings of the other two projection groups. Report both seeds individually. This diagnoses sensitivity to inference precision on a given trajectory. Only the four-seed training contrasts can test the training effect of the two split recipes.

## Local error at update 3,000

Run all 16 held-out batches once on each trained model after the readout comparison. Hook the native QKV and O inputs in every block. Apply each projection to exactly the same BF16 tensor and weight in MXFP8, NVFP4 and BF16. Require the reconstructed native result to equal the observed output. Apply the trained per-head QK norm separately to each result, retaining the same epsilons and affine weights. These comparisons stop before RoPE. The O input is held fixed, so this measures O rounding independent of upstream changes.

Accumulate BF16 reference power, candidate power, inner product and squared error in FP32 across batches. Pool across blocks before computing relative RMS, cosine similarity and gain (inner product divided by reference power). Average the two seeds separately for each training recipe. Ratios compare local errors in the same coordinate system. The fixed-weight readout above measures the change in the full model's predictions.
