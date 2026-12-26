# Restarting the 331M packed encoder

**AdamW and Muon plus AdamW resumed exactly through 93 more updates in independent processes.** The check used seed 742 from the [three-seed study](../README.md), with eight E128 blocks, one price update, four pools, learned routing gain and offset, RMS prenorm and QK norm. The saved state belongs to the experimental training harness.

| Optimizer | File size | Optimizer and buffer tensors | Step 105 loss | Step 198 loss |
|---|---:|---:|---:|---:|
| [AdamW](adamw742.json) | 3.97 GB | 491 | 1.245697 | 0.786638 |
| [Muon plus AdamW](muon742.json) | 2.65 GB | 411 | 1.894088 | 0.923963 |

Loss uses the regular 16-batch validation window. The two columns measure continued learning within each run. These scores differ from the separate large-window endpoints in the matched-time study.

1. Train to update 105, save FP32 masters, optimizer slots, model buffers, scale history, RNG, cursor and training history. Continue the original graph to update 198.
2. Start a new Python process. Build a fresh model and optimizer, compile and capture another training graph. Force all 16 writers through range recovery before testing restart. Reject an invalid file digest and a recipe changing four pools to one.
3. Restore into the warmed graph's allocations and regenerate packed weights. At 105 and 198, compare SHA-256 digests over names, shapes, dtypes and bytes for all optimizer and buffer tensors, CPU and CUDA generators, 98 ordinary parameters and 64 packed tensors. Compare every loss, masked accuracy and gradient norm through 198 and both validation scores with the original archived run.

The records retain the checkpoint digest and measurements. The temporary checkpoint is removed after both processes exit. This verifies restart on the same device and software stack. A different GPU, training recipe, or longer horizon needs separate qualification.

Run from the repo root in the [training environment](../protocol.md). Use GPU 0 for AdamW or GPU 1 for Muon and a fresh result path on a drive with space for the temporary checkpoint.

```bash
export CUDA_VISIBLE_DEVICES="$i" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.check_deep_e128_restart "$i" "$out"
python -P -m pytest -q tests/test_deep_e128.py
```

## Layer-local routing

[Cross-implementation restart](layer/README.md) repeats the comparison with the fixed E128 router installed on each layer of the restored model. The controls and restored runs match the snapshots above.

## Projection integration

A [separate GPU test](../../../../../tests/test_projection_integration.py) exercises the dynamic NVFP4 attention projections at three shapes. It performs a cold search with a 16-trial budget, repeats the lookup with different tensor addresses, then checks that the cache hit runs zero trials and zero qualification measurements. It compares the selected plan with the ordinary NVFP4 control under eager execution and fullgraph Inductor, with and without non-reentrant activation checkpointing. Explicit CUDA graph replay of the checkpointed path uses changed X, W and incoming gradients. Outputs and both gradients must match byte for byte with identical RNG advancement within each execution mode.

On both 5090s, D512 O and QKV at 4K selected BF16 saves. D768 O at 8K selected packed columns on both. The two cards chose different D768 schedules. The test permits any numerically correct winning plan. It checks the live tuning path independently of the fixed schedules in the 331M restart.
