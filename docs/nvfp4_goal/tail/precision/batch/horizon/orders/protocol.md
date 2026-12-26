# Sequence order and deployment precision

Follow the [4,500-update comparison](../protocol.md) with the same model, four initializations and devices. Test whether the close native result at a projected fixed time survives reshuffling and whether MXFP8 evaluation recovers some of the remaining loss on the same weights.

## Design

- Use a separate NumPy permutation per model seed (713 to 716 in order, permutations 81271, 32081, 94009 and 57251). Shuffle 513-byte examples intact, including their labels. Within each seed share the permutation across MXFP8, NVFP4 and selective MXFP8 V/O forward. Keep all hidden linear backward GEMMs in NVFP4 for both candidate arms. The attention core stays in BF16.
- Permute inside consecutive intervals ending at update 4,500, 4,829, the card's NVFP4 endpoint (4,875 or 4,876) and 4,900. Each recipe sees the exact original multiset of whole examples at its final budget. Across orders, the intermediate checkpoints can see different subsets. At shared step counts the three recipes see identical examples in identical order.
- Keep RMS prenorm, QK norm, FP32 RoPE, per-head QKV Muon, warmup and learning rates fixed. Match the original model initialization, board, initial scores, held-out split and CUDA RNG at every scored step. Keep optimizer state live after update 1,500. Check every recorded gradient interval for finite values, loss, clip frequency and step counters.
- Use 524,288 held-out targets at each checkpoint from the same disjoint split. Read the live weights in the training format, BF16 and MXFP8. Share every parameter object in the MXFP8 evaluation model. Require exact MXFP8-on-MXFP8 agreement, a fresh eager check against graph replay, and unchanged parameter and CUDA RNG digests around scoring. The readout measures quality, with no inference latency claim.
- The primary outcome is mean native validation loss and accuracy over the five points corresponding to 4,300–4,500 reference steps. Report equal data and projected equal time using the [previous paired step timings](../../timings.csv) and the same nearest-step rule. Do not change the stopping point after observing these runs. Report actual training intervals separately.
- Compare each common readout to the same readout on the control. Also compare changing the readout on the same trained weights. Contrast each shuffled native gap with its original-order gap within initialization. Report per-seed differences and paired two-sided 95% Student intervals across four seeds. The order study is paired with the original runs. Reusing initializations prevents counting the two studies as eight independent seeds. Keep the inherited single-endpoint control margins descriptive. The training corpus and task are unchanged.

## Reproduction

Use the archived batch and horizon results, source and environment specified in the [parent protocol](../protocol.md). Run on the same board as each original seed. Existing qualified outputs are validated and skipped.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_order --shard 0 &
worker=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_order --shard 1
wait "$worker"
python -m benchmarks.report_tail_order
```

## Timing caveat

Two GPU 0 workers for seed 713 (NVFP4 and mixed) were paused temporarily during local development measurements. The raw interval times include any pauses. The aggregate training table excludes the two affected rates. Training remained step-based, and the projected time budgets use only the independently measured, previously fixed group timings. No paused interval determines a stopping step.
