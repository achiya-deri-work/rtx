# Eight-block E128 matched training protocol

The [four-block experiment](../../bidi_phases/pools/conditioning/README.md) established the four-pool schedule. This follow-up doubles depth while leaving width, head size, expert shapes, training batch, sequence length, stochastic rounding, optimizer recipes and mask stream fixed. The larger model trains from scratch. Residual projection initialization follows the original depth rule.

## Model and precision

- Eight D768 blocks, 12 heads of dimension 64, prenorm RMSNorm, QK RMSNorm, compact FP32 RoPE and bidirectional BF16 attention. The byte embedding and output head share weights.
- One H512 shared SiTU and 128 H128 routed SiTUs in every block. Top four experts, five per-sequence Sinkhorn iterations, four quota pools of 16 sequences each, one hard price update and exact repair. Each layer learns a gain and a bias starting at 1 and −2 respectively.
- MXFP8 and NVFP4 cover both directions of QKV, O, shared and routed SiTU. This measures the full precision recipes, including NVFP4 expert weight publication in the optimizer. The routed NVFP4 leaves are placeholders. The optimizer owns FP32 masters and publishes two packed layouts per matrix. Each block has a gate/up writer and a down writer. The run checks peak summaries against the master weights and rejects any range recovery.
- Each run uses the same optimizer on both sides. GPU 0 uses AdamW. GPU 1 uses Muon for the residual projections and experts with AdamW for the remaining parameters. The larger batch of solver matrices preserves separate logical matrices, per-matrix norms and five iterations.

## Data and timing

Each update has 64 sequences of 512 positions. Mask 77 positions per sequence. The two arms share a single input tensor. The first 1,500 masked batches must match the archived seed. The extra NVFP4 batches use consecutive data, stopping before both validation windows. The regular window uses 16 batches at the end of the corpus. Both final comparisons use the preceding 128 batches with seed 19874, totaling 630,784 masked targets. Loss is in nats per masked byte. Error is one minus masked accuracy.

Each arm starts with 12 updates including compilation, warmup and CUDA graph capture. The following 1,488 updates run in four groups of ABBABAAB, BAABABBA, BAABABBA and ABBABAAB, with four-second gaps. Each letter covers 93 updates. Arm order reverses by board and seed. Setup and validation are outside the measured training clock. Phase times are the last replay in each window. Report training speed as the reciprocal median of within-group NVFP4/MXFP8 wall-time ratios.

After the 1,500-update comparison, the MXFP8 model stays fixed. NVFP4 continues with the same optimizer, RNG and stream of masked bytes. The stopping rule uses only measured durations. Each additional window contains at most 93 updates and leaves a small margin under the MXFP8 clock. Record every window including any overshoot. A clock match requires 99.5% to 100% of the MXFP8 training time. Scores are measured directly, without interpolation or validation-based checkpoint selection.

Both final NVFP4 models are also read through the MXFP8 implementation by copying the trained parameters, including BF16 materialization of routed masters. The procedure restores MXFP8 weights and requires that both native scores repeat exactly.

## Graph storage and controls

Only one training graph runs at a time on a single stream. Both graphs share a temporary allocation pool. Metrics are cloned outside graph replay. Weights, optimizer state, activation inputs and RNG states are independent or immutable across arm switches. The captured validation variant uses the warmed training forward on that stream and clones detached metrics before reusing temporary memory. Gradients are enabled during validation to retain the compiled training forward. There is no optimizer update during validation.

The isolated check separately constructs one model and one graph per process with a private pool and ordinary validation. Compare every loss, accuracy and gradient norm through step 384 and the complete regular validation score at step 384 against the paired result. Report its allocator high water mark separately. Incremental allocations in a shared pool depend on construction order.

## Reproduction

Use the [HOME training environment](../protocol.md) and the same local TinyStories byte array. Set i to physical board 0 or 1 and use a fresh output directory b. Run the independent checks in separate processes.

```bash
export CUDA_VISIBLE_DEVICES="$i" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH
mkdir -p "$b"
opt=adamw
if [ "$i" = 1 ]; then opt=muon; fi
for seed in 741 742 743; do
    flags=()
    if [ "$opt" = muon ] && [ "$seed" = 741 ]; then
        flags+=(--uncaptured-validation)
    fi
    python -P -m benchmarks.train_deep_e128 "$i" "$seed" "$b/${opt}${seed}.json" "${flags[@]}"
done
for arm in A B; do
    python -P -m benchmarks.check_deep_e128 "$i" "$arm" "$b/${opt}741_${arm}.json"
done
# After both boards finish
python -P -m benchmarks.report_deep_e128 "$b" --seeds 741 742 743 --isolated \
  --corpus training_data/tinystories-train-00000.byte_tokens.npy
# Reproduce the active scorecard from the repository records
python -P -m benchmarks.report_bidi_targets "$b/active.csv" --active
```

On seed 741 the Muon process used ordinary uncaptured validation. Pass `--uncaptured-validation` on that run for the original behavior. The AdamW run used captured validation because ordinary validation exceeded memory. Both use the same compiled forward. The first Muon run was already running when validation capture was added to the file. Its source digest was taken at completion and includes that later change. Both isolated checks used ordinary validation. Training graph memory sharing was enabled on both cards.
