# Does upgrading just the first QKV weight gradient improve learning?

The [held-out diagnostic](../head_muon/README.md) found the largest local Muon direction error in block 1. Compare the archived per-head five-step NVFP4 control to two new runs per seed. Compute only QKV dW of block 1 in either BF16 or MXFP8. Retain the exact NVFP4 forward product, NVFP4 dX, existing gradient scale random draws and NVFP4 SiTU in all blocks. Keep O and every projection in blocks 2–16 unchanged. Test that the upgraded dW equals the corresponding reference and that dX, output and random state equal those of the prior implementation. The existing pack still prepares both axes for this experiment.

Use the [16-block D512 protocol](../head_muon/protocol.md), including RMS prenorm, QK norm, FP32 RoPE and BF16 causal attention. Pair by seed, initial weights and predictions, token windows, LR, device and RNG. Report the average native loss over steps 2,600–3,000, with common BF16 readout, accuracy and clipping. Estimate changes with one paired difference per seed and two-sided 95% Student intervals. Test the same one-sided frozen endpoint limits against all-MXFP8 per-head Muon. This is an exploratory screen. The byte vocabulary and its first-block rank distribution may limit transfer.

```bash
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_tail_first_dw.py
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_first_dw --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_first_dw --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.report_tail_first_dw
```
