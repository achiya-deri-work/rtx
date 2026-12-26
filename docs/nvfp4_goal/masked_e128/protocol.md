# E128 bidirectional training protocol

Use the D768, four-block SiTU architecture and schedules from the [grouped optimizer writer study](../directional/writeback/holdout/README.md). This experiment changes the task to [masked bytes](../masked_e32/protocol.md). Each attention block has 12 heads of width 64, QK RMSNorm, FP32 rotary tables, bidirectional BF16 attention and no sink. Each FFN has a shared H512 branch and 128 routed H128 experts with top four per token. Both residual branches use RMSNorm before the branch. The embedding and vocabulary head share BF16 weights. The input has 258 symbols, and the loss excludes the mask class.

- Train 64 sequences of length 512 per update. Corrupt 77 positions in each sequence. Score 4,928 hidden targets per update and 78,848 at validation. The training stream uses the first 49,152,000 TinyStories bytes. The last 524,288 bytes are reserved for validation. Seeds 741–743 control initialization and training masks. All models use the same validation masks. A seed changes neither window order nor the optimizer recipe.
- Compute the router's BF16 projections with FP32 output. Run five Sinkhorn iterations per 512-token sample. Each expert gets soft mass 16 per sample. Pool QB and exact repair over all 32,768 real tokens. Capacity is 1,024 hard assignments per expert across the entire pool. Other samples can affect hard selection. The optimized NVFP4 bank and the MXFP8 control both call the same sample-aware routing method.
- A uses MXFP8 and B uses NVFP4 for QKV, O, shared and routed SiTU forward and backward. B publishes both directional routed weight layouts from FP32 optimizer masters, using delayed outer scales. Each replay checks range flags. At every timing boundary verify each bank's new maximum against the master rounded to BF16. Reject runs with repairs or nonfinite state. Report this prepared path separately from fresh packing.
- Retain the existing 32K schedules for each format. This is a transfer test. The schedule file was selected in an earlier study. No claim of optimal tuning on bidirectional data follows. Keep AdamW on GPU 0 and Muon plus AdamW on GPU 1. Compare precision within each optimizer. Differences between optimizers can include device effects.
- Use fullgraph compiled training with CUDA graph replay. After 12 warmup updates, measure four groups in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps. Swap the letters on odd seed plus board index. Each letter is 93 consecutive updates, including input copy, gradients, clipping, optimizer and publication. Validation and compilation are excluded. Percentiles summarize 16 window means per arm. Phase events sample the last replay per window. Memory is incremental allocation within one process hosting both arms.
- Validate after warmup and every window. At each group end, copy the current NVFP4-trained weights to the MXFP8 model for a common readout. Restore the control and require both native scores to repeat. Routed placeholder parameters have no usable data, so read routed weights from FP32 masters rounded to BF16. For the wall-time comparison use the first measured MXFP8 checkpoint at or beyond the NVFP4 training clock. Record the additional seconds given to MXFP8. Leave the comparison empty if no checkpoint reaches that time.

## Reproduction

Use the [study environment](../directional/method.md) with HOME GPUs, a local TinyStories shard and a new output directory. Recreate the masked bytes when verifying the results.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.train_masked_e128 adamw "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.train_masked_e128 muon "$out" &
muon=$!
wait "$adam"
wait "$muon"
CUDA_VISIBLE_DEVICES="" python -P -m benchmarks.report_masked_e128 "$out" \
    --corpus training_data/tinystories-train-00000.byte_tokens.npy
```

## Verification

Rebuild the [interactive dashboard](index.html) with `python -m benchmarks.plot_masked_e128 "$out"`. Run `python -m pytest -q tests/test_masked_routing.py tests/test_masked_e128.py tests/test_masked_e128_archive.py` on an SM120 device. The attention regression sends a nonzero value at the second token and checks its contribution to the first output and gradient in both projection implementations. The router regression exercises 64 samples, 128 experts and width 768. It checks the per-sample transport and adjoint against a PyTorch reference, cross-sample isolation before QB, exact pooled capacity, distinct assignments, metadata inversion, normalized weights and input gradients.

For the BF16 projection adjoint the initial GPU 0 comparison had one entry outside the FP32 pointwise tolerance. The observed values were −0.00250244140625 and −0.0025177001953125, adjacent BF16 values. Relative L2 error was 0.00007157. The added test retains the FP32 comparison separately. The BF16 case requires relative L2 below 0.0001, allows at most one adjacent BF16 code wherever the FP32 comparison fails and still requires zero gradients outside the active sample. Both 5090s passed both 32K cases. This check measures rounding of the router adjoint independently of training loss.
