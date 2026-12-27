# Optimizer coverage in the 303M sparse byte encoder

The five arms separate expert optimization, attention optimization and adding a learned change of basis on each side of the encoder. All arms keep the tied vocabulary matrix, every router parameter and all RMSNorm weights on AdamW.

| Arm | Routed gate, up and down | Attention Q, K, V and O | Two interfaces | Total parameters |
|---|---|---|---|---:|
| A | AdamW | AdamW | Absent | 302,625,040 |
| B | Muon | AdamW | Absent | 302,625,040 |
| C | Muon | Muon | Absent | 302,625,040 |
| D | AdamW | AdamW | AdamW | 303,804,688 |
| E | Muon | Muon | AdamW | 303,804,688 |

B versus A measures switching the 1,440 logical expert matrices. C versus B measures extending Muon to the 32 attention matrices. Each layer has a single stored QKV weight, split into three independent 768 × 768 solves. Each output projection gets its own solve. C and E apply Muon to 301,989,888 parameters.

D versus A and E versus C measure the two added projections together. E versus D measures changing optimizer coverage with the interfaces held fixed. This design cannot attribute a gain to either interface individually.

## Where the interfaces sit

The input projection follows the token embedding. The output projection follows the final RMSNorm and feeds the tied vocabulary classifier. Both are bias-free 768 × 768 linear maps with separate FP32 master weights and BF16 computation. Identity initialization consumes no random draws. The model continues to share a single embedding and classifier weight. No skip connection bypasses either projection.

## Matched training

Each seed uses the same initial shared weights, windows, masks, validation set and held-out documents across arms. Compare seeds 842, 841 and 843 independently before averaging paired differences. Each run uses 3,000 updates of 60 sequences of 512 bytes, or 92.16M input tokens. Sinkhorn operates per sequence and assignment balances groups of 15 sequences. The routed experts use NVFP4 forward and MXFP8 backward. Attention and the QKV projection use MXFP8.

All arms use the existing masking and LR schedule, a peak base LR of 0.00035, global gradient clipping at 1 and matrix weight decay of 0.1. AdamW uses FP32 moments with betas 0.9 and 0.95. Muon uses FP32 momentum, Nesterov at 0.95, five BF16 Newton–Schulz iterations and the Torch match_rms_adamw LR adjustment. The comparison fixes the recipe across arms. It does not estimate the optimum LR for each optimizer.

## Reproduce one arm

Run from the repository root in the RTX environment with the prepared FineWeb corpus. Use a fresh run directory and a separate checkpoint archive with enough space for six checkpoints per arm.

```bash
arm=C
seed=842
root=autotune_logs/coverage
run="$root/$arm-$seed"
corpus=training_data/byte150/fineweb.npy
python -m benchmarks.train_sparse_mlm "$run" swiglu --corpus "$corpus" \
  --optimizer-study "$arm" --seed "$seed" --steps 3000 --lr .00035 \
  --attention mxfp8 --qkv vector --warp-norm --execution wide --outer-scales hybrid \
  --windows-per-update 4 --sequence-transport --ordered-combine-norm --inverse-pack \
  --swiglu-pack recompute --log-every 50 --eval-every 500 --save-every 500 \
  --val-batches 32 --keep-eval-checkpoints --async-checkpoint \
  --checkpoint-archive "${ARCHIVE:?Set ARCHIVE to a separate directory}/$arm-$seed"
python -m benchmarks.compare_sparse_sequence "$run" "$run.json" --corpus "$corpus"
python -m benchmarks.sparse_optimizer_report "$root"
```

Training logs contain loss, accuracy, clipping and throughput. Each evaluation also saves a per-matrix CSV. The field `change_over_prior` covers the interval since the preceding checkpoint. The field `update_over_weight` measures the single optimizer step ending at this checkpoint using the pre-step FP32 master as denominator. The extra snapshot affects peak allocation. Training time excludes evaluation and synchronous checkpoint staging. End-to-end timing including validation and saves is in the evaluation JSON.

The report compares final sequence-routing scores on held-out documents and checks shared initialization, data and mask streams. Time to 0.70 validation loss uses the first observed crossing at 500-step resolution. Compare speed on the same GPU when drawing performance conclusions.

## Follow-up on encoder interfaces

Use `--interface-study` in place of `--optimizer-study` in the command above, with a fresh output and archive directory. The follow-up repeats C and E because the table lookup and supervised head have changed. All seven arms use the same residual Muon partition. The boundary projections and vocabulary parameters use AdamW.

| Arm | Before lookup | After final RMSNorm | Classifier |
|---|---|---|---|
| C | Direct | Direct | Tied |
| E | Linear | Linear | Tied |
| F | RMSNorm → linear | Linear | Tied |
| G | RMSNorm → SwiGLU | Linear | Tied |
| H | Linear | SwiGLU | Tied |
| I | RMSNorm → SwiGLU | SwiGLU | Tied |
| J | Direct | Direct | Separate copy at initialization |

The non-residual interfaces use PyTorch BF16 linear operations with width 768 throughout. Input projections transform the 258-row embedding table once per forward. The normalized variants scale their result to approximately the original embedding RMS at initialization. Output projections act on contextual states. Compare I with G and H with E to test whether a nonlinear head helps with output separability. Compare G with F to isolate a nonlinear input parameterization. All arms retain the classifier GEMM.

Training gathers the supervised positions by label, including unchanged and randomly replaced bytes. The CUDA graph has 10,240 slots with ignored padding. Overflow raises an error. Validation and held-out evaluation use full positions. Input and output SwiGLU weights use separate seed offsets so each common end starts identically across arms. Nonlinear arms need not start with identical logits.

At each evaluation the first fixed validation batch also supplies the effective input table spectrum, stable rank, gradient norms and input versus classifier vocabulary gradient cosine. The cosine covers the 257 shared rows and excludes the mask row. In J the comparison is between independent parameters. These measurements use a separate autograd probe and do not update the model.
