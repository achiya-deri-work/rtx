# Dense bidirectional training protocol

Use 16 sequences of 512 TinyStories bytes per optimizer step. Both models have a tied 258-row embedding and output head. They use BF16 bidirectional SDPA, heads of width 64, FP32 RoPE tables, QK RMSNorm, two residual branches with RMSNorm before each, and SiTU-GLU. They have no router, post-branch norm or sink. D512 has six blocks with H1280. D1024 has eight with H2560. Each width has one frozen set of training schedules shared by both GPUs, both optimizers and all seeds.

## Controls

- Draw weights in FP32 from a zero-mean normal with standard deviation 0.02 truncated at ±0.04, then round to BF16. For O and down divide both standard deviation and bounds by the square root of twice the depth. Require identical initial parameter digests between precisions and optimizers for each width and seed.
- Each update masks exactly 77 positions per sample, scoring 1,232 targets. Keep the first 12,288,000 bytes in order and reserve the last 131,072 bytes for validation. Use independent masks for training across seeds 741–743 and one common validation mask. The validation set has 19,712 targets. Exclude the mask class from predictions. Corpus and mask hashes are checked across both widths.
- A uses MXFP8 forward and backward for QKV, O and both SiTU projections. Save BF16 gate and up preactivations and a packed MXFP8 product. B uses direct NVFP4 projection gradients, 4/6 forward fitting and stochastic gradient rounding. Dense SiTU uses 1×16 forward scales, row equalization and paired RHT16 in backward. Both models pay for fresh weight packing. No optimizer packs weights.
- Select SiTU using eight NVFP4 trials with split-K available and all three MXFP8 saved-SiTU gate tiles. Check outputs and all three gradients against the FP32 reference. Projection selection uses eight trials per format. D512 reuses the [8K GPU 0 measurements](../training_tuning/full_n/README.md). D1024 uses a fresh search. The [small](d512/plans.json) and [large](d1024/plans.json) plans include the selected configurations and the source or observations. Selection timings are separate from the paired end-to-end measurements.
- Keep the existing optimizer recipes. Use FP32 masters, global gradient norm clipping at 1, constant learning rate 0.0003 and weight decay 0.1. GPU 0 uses fused AdamW with betas 0.9 and 0.95. GPU 1 uses AdamW for the tied embedding and norm parameters, with Nesterov Muon on every hidden matrix. Use five Newton–Schulz iterations, momentum 0.95 and a learning-rate multiplier of 0.2 times the square root of each logical matrix's larger dimension. Split QKV into 64-row heads and gate/up into two matrices. Use the reference dense implementation for both precisions. The existing grouped optimizer supports narrower shared experts. Compare formats within an optimizer. Absolute comparisons across optimizers include device differences.

## Measurement

Compile the forward and masked objective with fullgraph Inductor. Capture training including clipping, updates and metrics in a CUDA graph on a non-default stream. Twelve warmup updates count toward the training budget. After warmup, run ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Swap letters for odd seed plus GPU index. Each letter advances its own model by 93 updates. Time input copy through metric readback. Exclude setup, validation and gaps. Report wall and GPU timing percentiles over 16 window means per arm. Per-phase events sample the last update in each window. The per-seed speed is the reciprocal median of four within-group NVFP4/MXFP8 latency ratios. Report the median speed over seeds. Allocations are incremental within a paired process, including graph pools. Setup peaks do not estimate single-model capacity.

Score held-out targets after warmup and each window. At each group boundary also score NVFP4-trained parameters in the MXFP8 graph. Restore the MXFP8 model and require both native scores to repeat exactly. Check finite histories, gradients and final optimizer state. For the training-time comparison give MXFP8 its first measured checkpoint at or beyond NVFP4 elapsed time. This can credit MXFP8 up to one extra window. Local loss fluctuations can change which precision wins. Keep fixed-update scores separate.

## Reproduction

Use the [HOME study environment](../masked_e128/protocol.md) with the local TinyStories shard and separate idle 5090s. The archived plans reproduce the selected algorithms. To repeat selection in a new directory run `python -P -m benchmarks.tune_masked_dense WIDTH NEW_DIRECTORY` on GPU 0 for 512 or GPU 1 for 1024. Reselecting can change both schedules and training histories.

Set `work` to one new absolute directory shared between shells. Choose `i=0` for AdamW and `i=1` for Muon plus AdamW.

```bash
set -e
export CUDA_VISIBLE_DEVICES="$i" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 CUDA_HOME=/usr/local/cuda-13.2
opt=adamw
widths=(512 1024)
if [ "$i" = 1 ]; then opt=muon; widths=(1024 512); fi
for width in "${widths[@]}"; do
  dst="$work/d$width"
  mkdir -p "$dst"
  flags=()
  if [ "$i" = 0 ]; then
    cp docs/nvfp4_goal/masked_dense/d"$width"/plans.json "$dst/"
    flags+=(--snapshot "$dst/nv741.pt")
  fi
  python -P -m benchmarks.train_masked_dense "$opt" \
    "docs/nvfp4_goal/masked_dense/d$width/plans.json" "$dst" "${flags[@]}"
done
```

After both jobs finish, regenerate the tables and dashboards with the following command.

```bash
python -P -m benchmarks.report_masked_dense "$work" --corpus training_data/tinystories-train-00000.byte_tokens.npy
```

## Interpreting the tables

The [model summary](models.csv) reports loss in nats per masked byte and accuracy as a fraction. Columns ending in `pp` are percentage-point differences. Signed differences use NVFP4 minus MXFP8. The last-four average summarizes updates 1,221, 1,314, 1,407 and 1,500, each evaluated on the same held-out bytes. It is a sensitivity check on the endpoint. These observations within one trajectory are correlated. There are three independent initialization and mask seeds per configuration. The common readout changes precision only at evaluation and cannot by itself separate forward and gradient effects during training.

The body ratio divides summed median MXFP8 forward and backward times by the same NVFP4 sum. Given those sums A and B, the largest common optimizer time that could reach 1.30× is approximately (A − 1.30 B) / 0.30. A negative result means that even eliminating the optimizer in both arms would miss. This estimate omits gaps between phase events. It does not predict an achievable optimized implementation.

## Inference

Restore the AdamW seed 741 NVFP4-trained BF16 parameters for both widths. Require the original initialization and validation digests and an exact repeat of the training-mode held-out loss and accuracy under the frozen schedule. Copy the parameters to a fresh model with bidirectional attention. Keep the embedding tied, retain QK RMSNorm and prepare the same trained weights in BF16, packed MXFP8 and packed NVFP4. Both packed paths cover QKV, O, gate/up and down. The packed MXFP8 SiTU comparator uses the study's `FrozenDense` implementation. Use the extensive policy inside `rtx.inference()`. It measures legal candidates for each unique shape and reuses winners across layers.

For cold setup, time packing and first calls separately. Warm each shape twice. On restart require identical checkpoint metadata, storage, eager output hashes, plans, tuning journals and winner records. Compile and capture a full graph per model and shape. Each timed observation includes copying 16 distinct resident inputs into the graph's buffer and running the model through all vocabulary logits, reported per call. Require exact agreement with the compiled callable over the cycle before and after interleaved measurement. Use the same four timing groups and gaps as training, reversing the order on board 1. Report the median of four within-group reference/NVFP4 ratios. Score 19,712 hidden targets on the 512-byte windows. The 128-byte prefix keeps only originally hidden positions within the prefix.

Use the previously saved snapshots, one new cache per width and separate processes for cold setup and restart. The loader checks the archived training result for that width, so a training run using newly selected schedules may require a new reference.

```bash
width=1024
if [ "$i" = 1 ]; then width=512; fi
dst="$work/d$width"
cmd=(python -P -m benchmarks.qualify_masked_inference "$i" 741 "$dst/nv741.pt" "$dst/cache" --dense "$width")
"${cmd[@]}" "$dst/inference.cold.json"
"${cmd[@]}" "$dst/inference.timed.json" --reload "$dst/inference.cold.json"
```

The report verifies snapshot provenance against the archived training logs. To regenerate the checked-in table run `python -P -m benchmarks.report_dense_inference`.
