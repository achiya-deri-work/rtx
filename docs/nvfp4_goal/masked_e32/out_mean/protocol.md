# E32 O input gradients and sequence means

[Study](README.md) · [Training](../../../../benchmarks/train_e32_out_mean.py) · [Gradient replay](../../../../benchmarks/trace_e32_out_mean.py) · [Audit](../../../../benchmarks/report_e32_out_mean.py) · [Tests](../../../../tests/test_e32_out_mean.py)

## Question

Does the sequence correction tested on [dense D512](../../masked_dense/directions/gradients/output/README.md) improve the six-block bidirectional E32 encoder? Test the effect separately with the standard packer and the [two-choice dX packer](../selective_dy/README.md). Use the same seeds and validation targets that informed the choice of that packer. This study measures interactions on these runs. It cannot confirm generalization to new tasks or seeds.

## Intervention

Let A be the input to the attention output projection, Y = A Wᵀ and G the upstream gradient dY. The gradient returned to the attention core is dA. The control uses NVFP4 for both backward products and returns BF16 gradients. For each sequence of 512 positions let m denote the mean over positions. Add a vector to every row of the BF16 input gradient before the attention backward.

    residual = m(G) W − m(dA)
    corrected = BF16(dA + residual)

Use the original BF16 G and W cast to FP32 with FP32 means, matrix multiplication, subtraction and addition. Prior to final rounding this gives the correct sequence mean up to FP32 arithmetic while leaving all within-sequence differences intact. The extra product has shape [16, 512] × [512, 512] in each block. This estimates one shared error vector. It does not require decoding low-precision operands or using any information about which positions were masked.

| Key | Incoming gradient pack for dX | Sequence correction |
|---|---|---|
| mx | MXFP8 throughout the four linear groups | Off |
| nv | Standard NVFP4 | Off |
| qko_dx | Two-choice QK and O | Off |
| mean | Standard NVFP4 | On |
| pair_mean | Two-choice QK and O | On |

In the four NVFP4 arms the actual dX and dW products stay NVFP4. All six O projections receive the same policy. The two-choice packer fits each group of 16 dY channels using divisors 6 and 4 in the Q, K and O regions. It keeps the existing stochastic scale draws. The payload choice for V stays standard, although V shares the QKV outer factor. All local dW rules stay fixed. A changed dA can still affect the gradient reaching earlier layers.

## Training

We reuse the [E32 recipe](../gradients/protocol.md) and the exact [selective packing control](../selective_dy/protocol.md) graph schedules. Each update sees 16 × 512 TinyStories positions with 77 masked bytes per sequence. The model has six D512 blocks, RMS prenorm, QK RMSNorm, FP32 rotary tables, bidirectional BF16 attention, a shared H512 SiTU and 32 H128 experts with four selected per token. Sinkhorn operates independently per sequence. Quotas and repair pool all 8,192 tokens. The three training seeds are 741, 742 and 743. Each sees 12.288M positions and 1.848M hidden targets in the same order over 1,500 updates.

GPU 0 runs AdamW. GPU 1 runs full five-iteration Muon for the hidden matrices with AdamW elsewhere. All variants retain the original learning rates, global clip of 1, initialization, BF16 weights and FP32 masters. Compare precision within each optimizer. Differences in absolute throughput across boards also reflect the card, clocks and cached schedules.

Each seed has fresh weights and optimizer state. Subsequent seeds reuse the captured CUDA graphs after resetting all buffers, input batches and RNG. Exact agreement with the archived MXFP8, standard NVFP4 and two-choice histories, five checkpoints, larger-window scores and final RNG is required. The audit checks first-step forward equality and distinct gradient norms among the NVFP4 arms. It checks finite losses and gradients throughout and finite final optimizer state.

The primary metric is mean native loss in nats per hidden byte on 157,696 targets at the end. A second readout uses the same trained parameters through a common MXFP8 evaluator on those targets. The training curves use a separate 19,712-target window. We also compare the mean of the last two checkpoints on this smaller window. Report per-seed differences and their sample standard deviations. Negative loss changes favor the candidate.

After 12 startup updates each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement by seed and board. Each letter represents 93 consecutive complete updates. Groups have four-second gaps. Wall time includes input copy, gradient clipping, optimizer and metric readback. Exclude compilation, validation and gaps. Phase metrics use the last update of each window. Paired speed is the reciprocal median of 12 group latency ratios. Per-seed p95 and p99 use window averages. Summary p95 and p99 use group medians. Allocation figures are incremental over prior resident arms on seed 741. Subsequent seeds reuse storage.

## Estimated time budgets

For each seed and variant, the [MXFP8 replay](../../../../benchmarks/clock_e32_out_mean.py) evaluates actual MXFP8 weights at the first whole update covering the estimated cost of 756, 1,128 and 1,500 NVFP4 updates. For a budget of N steps the MXFP8 step is 12 + ceil((N − 12) / paired speed). Preserve the original 1,500-step schedule in both runs. This approximates elapsed training time with a constant throughput ratio after startup. Validation loss is measured directly. The original 1,500 MXFP8 training readings must match exactly, as must the final two evaluation windows.

## Fixed-state diagnostic

Use a separate diagnostic graph that records slot IDs and scores. Its extra operations are excluded from timing. At 25 updates from 1 through 1,500, save model and optimizer state, expert maxima and CUDA RNG, apply all four NVFP4 rules independently and compare with a reference that uses the identical NVFP4 forward and MXFP8 backward throughout. Resume the standard NVFP4 trajectory. Require identical forward metrics, assignments, score bits and RNG position. Verify the reference and standard arm against the [original archive](../gradients/README.md) and each candidate against the first training update. The last block's raw O weight gradient and all following raw expert gradients must be identical under all four NVFP4 rules.

We pool squared energies over six blocks before taking the relative L2 error and use medians across the paired states. The early V count is per head, using the 10 sampled updates through step 64, 6 blocks, 8 heads and 3 seeds for each optimizer. A crossing means the norm of that head's V weight gradient exceeds 1.10× its reference. The late window covers 11 sampled updates per seed from step 384. The actual FP32 master update includes momentum, clipping and weight decay.

## Reproduction

Use the [pinned training environment](../protocol.md), a fresh directory for `b` and the local byte-token shard. Run each board with its matching optimizer. The archive is keyed to the original GPU UUIDs and PyTorch build.

```bash
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    python -P -m benchmarks.train_e32_out_mean "$i" "$b"
    python -P -m benchmarks.trace_e32_out_mean "$i" "$b"
    python -P -m benchmarks.clock_e32_out_mean "$i" "$b"
done
python -P -m benchmarks.report_e32_out_mean --root "$b" \
    --corpus training_data/tinystories-train-00000.byte_tokens.npy
```

Run `python -P -m benchmarks.report_e32_out_mean` to rebuild the local tables and interactive comparison from the archived runs. The optional corpus argument additionally checks the larger held-out byte range and mask. Use `--training-only` to check timing and learning records without the gradient probes.
