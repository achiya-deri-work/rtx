# Training 152M-parameter byte models on FineWeb-Edu

The causal decoder trained for 1,006,632,960 positions in each precision. MXFP8 cost **0.00047 bits per next symbol** on 8,379,169 unseen predictions. A separate comparison with the same BF16 scorer found a smaller difference of 0.00029 bits. These results cover one matched seed and a model trained from scratch. [Frozen TinyLlama](../../tinyllama_attention/README.md) measures switching attention arithmetic after training.

## Causal MHA

| Training | Scoring | Bits per target ↓ | Top-1 accuracy |
|---|---|---:|---:|
| BF16 | BF16 | 1.171429 | 75.195% |
| MXFP8 | BF16 | 1.171721 | 75.183% |
| BF16 | MXFP8 | 1.171638 | 75.191% |
| MXFP8 | MXFP8 | 1.171900 | 75.180% |

The native difference had a 95% paired window bootstrap interval of +0.00015 to +0.00080 bits. Scoring both in BF16 gave an interval of −0.00004 to +0.00063. The intervals condition on the trained checkpoints and resample the same 512 windows with replacement 5,000 times. They do not measure variation across training seeds. Switching BF16-trained weights to MXFP8 for scoring alone cost 0.00021 bits.

All 60 periodic input hashes matched, all updates were finite, and checkpoint loading verified all FP32 parameters and AdamW moments. The final routine validation losses were 1.17842 and 1.17904. [Training curves and summary](causal_summary.json) · [BF16 holdout](causal_holdout_bf16.json) · [MXFP8 holdout](causal_holdout_mx.json). In the summary, two-letter keys identify training then scoring, with b for BF16 and m for MXFP8.

## Bidirectional MHA

This pair completed 36,864 updates or 603,979,776 input positions per model. It predicts independently selected bytes with a 30% mask rate through the plateau and 15% during cooldown. Training replaces selected bytes with a mask 80% of the time, random bytes 10% and unchanged bytes 10%. Evaluation always hides all selected bytes at 15%. All 36 input hashes matched. The extra holdout contains 1,258,046 hidden targets in 512 windows.

| Training | Scoring | Bits per target ↓ | Top-1 accuracy |
|---|---|---:|---:|
| BF16 | BF16 | 0.274969 | 94.225% |
| MXFP8 | BF16 | 0.274789 | 94.246% |
| BF16 | MXFP8 | 0.275312 | 94.220% |
| MXFP8 | MXFP8 | 0.275085 | 94.243% |

The native difference was +0.000116 bits with a paired window interval of −0.000776 to +0.001034. With common BF16 scoring, the difference was −0.000180. Both are small relative to sampling uncertainty. These masked losses use a different objective and target population from the causal decoder.

[Training summary](bidi_summary.json) · [BF16 holdout](bidi_holdout_bf16.json) · [MXFP8 holdout](bidi_holdout_mx.json)

## Recipe

- Fresh initialization, seed 841. Each model has 151,823,752 parameters, 17 blocks, width 1,024, eight 128-wide heads, gated GELU width 1,536, tied embeddings, pre-LayerNorm, Q/K RMSNorm, learned gains and split-half RoPE with base 160,000. Both cards ran the same input sequence within each task. GPU assignments swapped between tasks.
- BF16 linears, FP32 master weights and AdamW states, gradient norm clipping at 1. Peak learning rate 0.0003, linear warmup for 1/16 of training, constant plateau and cosine decay to one tenth over the final fifth. The private MX schedule 8 uses square MXFP8 attention operands and FP32 dQ accumulation. Each graph replay consumes updated packed boundaries and positions.
- [FineWeb-Edu sample/10BT, first shard](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT). We skipped documents under 384 UTF-8 bytes and exact duplicates, inserted separator ID 256, and took the first two billion positions from 418,059 documents including a partial last document. Each step uses 16,384 positions drawn without replacement. Attention resets at document boundaries, window boundaries and after 1,024 positions. Next-token labels exclude the last query per segment.
- Routine validation uses the final 32 windows separated from training at a document boundary. Each task's extra holdout excludes its training windows and neighbors, checks for document boundaries in both neighbors, and uses identical offsets for all four comparisons. Related text elsewhere in the corpus is possible.
- RTX snapshot `198d1b1`, Torch 2.15.0+cu132, Triton 3.9.0, two HOME RTX 5090s. Local runs live under `research_data/byte_attention_198d1b1/scale150/{causal841,bidi841}`. Each task uses separate `bf16` and `mx` subdirectories with configs, per-step metrics and a rolling `last.pt`. GPU sharing during part of the causal run makes training times unsuitable for speed comparisons.

## Reproduce

Use a fresh output directory with the isolated RTX snapshot and the accompanying benchmark scripts. Run each precision on its own GPU.

```bash
pin=87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
curl -fLsS "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/$pin/sample/10BT/000_00000.parquet" -o shard0.parquet
echo 'b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871  shard0.parquet' | sha256sum -c -
python -m benchmarks.prepare_byte_attention shard0.parquet fineweb.npy
for task in causal bidi; do
  steps=61440
  gpu=0
  if [ "$task" = bidi ]; then steps=36864; gpu=1; fi
  for mode in bf16 mx; do
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.train_byte_attention --corpus fineweb.npy \
      --output "${task}841" --tasks "$task" --precision "$mode" --layers 17 --head-dim 128 \
      --steps "$steps" --interval 1024 --checkpoint-interval 8192 --val-batches 32 --lr 0.0003 &
    gpu=$((1-gpu))
  done
  wait
  python -m benchmarks.report_byte_attention "${task}841" --tasks "$task"
  for mode in bf16 mx; do
    python -m benchmarks.evaluate_byte_attention "${task}841" --tasks "$task" --corpus fineweb.npy \
      --eval-precision "$mode" --batches 512 --output "${task}_holdout_$mode.json"
  done
done
```
