# 303M sparse encoder training recipe

Use **MXFP8 QKV with warp RMSNorm backward** (arm D). On RTX 5090s this
averaged **395.8k tokens/s**, 13.0% faster than BF16 QKV with the original
RMSNorm backward. Peak allocated memory rose by 145 MiB to 4,063 MiB.

## Model and precision

| Component | Setting |
|---|---|
| Byte MLM | 8 pre-norm blocks, width 768, 15 × 512 tokens per update |
| Attention | Bidirectional CuTe MXFP8, 12 heads × 64, QK RMSNorm and RoPE |
| QKV | Combined MXFP8 projection, ping-pong GEMM, `vector_quad` backward packing |
| Routing | Balanced top-4 over 60 experts, BF16 projection with FP32 scores, no shared expert |
| Experts | SwiGLU width 256, NVFP4 forward and MXFP8 backward. Hybrid scaling uses RMSNorm bounds and updates weight scales during AdamW |
| Execution | `torch.compile` and CUDA graph replay, compact AdamW with FP32 master weights and BF16 expert moments |

## Run one seed

From the repo root, use the study’s FineWeb byte corpus and a fresh output
directory. The measured runs used Torch 2.15.0+cu132 and CuTe DSL 4.9.

```bash
python -m benchmarks.train_sparse_mlm runs/303m-841 swiglu \
  --corpus training_data/byte150/fineweb.npy \
  --attention mxfp8 --qkv vector --warp-norm \
  --execution compact --outer-scales hybrid \
  --steps 12000 --seed 841 --lr 0.00035 \
  --log-every 50 --eval-every 500 --val-batches 32 \
  --save-every 3000 --keep-eval-checkpoints
```

Each run processes 92.16M tokens. Warm up for 750 steps, then hold the peak
learning rate through step 9,600. The trainer applies cosine decay over the
last 2,400 steps and lowers masking from 30% to 15%.

For the matched control, change the output directory and omit
`--qkv vector --warp-norm`. Across [three seeds](sparse_qkv_long.md), arm D
averaged 0.00050 bits better on the document holdout and 0.00317 bits worse
on regular validation. The holdout difference was smaller than seed variation.
