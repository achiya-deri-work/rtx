# Trained E128 inference protocol

Reconstruct the NVFP4 side of the [masked E128 training study](../protocol.md) for seed 741 on the same board and PyTorch version. Check initialization, training data and mask hashes, the training history at every one of 1,500 steps, range flags and all native validation scores. The training model keeps scalar placeholders for routed parameters. Restore the routed matrices from the optimizer's FP32 masters rounded to BF16 and require exact agreement with the archived final MXFP8 evaluation. Check the state hash after a strict reload. Preserve the tied embedding and vocabulary head.

## What changes

Each comparison uses one fixed set of learned weights for all three formats. QKV, O and the shared and routed SiTU matrix products use the nominated precision. All three retain BF16 bidirectional attention, FP32 rotary tables, QK RMSNorm, prenorm RMSNorm and the same router. The packed NVFP4 path uses frozen H128 expert weights with square scales. Training used directional packs with delayed factors. A change in packing or expert assignment can change predictions. Compare frozen formats within a row. The [native training comparison](../../masked_penalty.md) answers a different question.

The 1,024 validation sequences have 77 hidden bytes each. Score only these positions, with FP32 cross-entropy and FP64 summation. At 128 tokens, take the prefix after masking and use the 19,667 remaining targets. For 512-token samples, use 78,848 targets at every batch size. Run Sinkhorn independently per sample. Pool QB and exact repair across the batch, using segmented quotas from 512 proposals for all paths. At 128, 512, 4,096, 8,192 and 32,768 tokens the respective capacities are 4, 16, 128, 256 and 1,024 assignments per expert. Changing batch geometry can affect expert selection.

## Tuning and timing

Use `rtx.inference()` with extensive first-use tuning, inline SiTU and shared-input options. MXFP8 uses packed projection weights and frozen MXFP8 expert weights. Revisit all five shapes after restarting Python. Require unchanged state, source, policy, tuning journals, winners, stored bytes, plans and eager output digests. Compile each case as a full Inductor graph with static shapes. Score the compiled model and capture a CUDA graph manually. Replay 16 different batches before and after timing. Each replay must match the corresponding compiled logits exactly. Record the first batch's eager-to-compiled relative L2 separately.

Each sample measures the mean GPU time of 16 changing-input replays including the device copy of input IDs and full inference to logits. Each format has 16 samples per paired comparison. Use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB, four seconds apart. GPU 1 complements the order. Use the median of four ratios of within-group median latency. Timing excludes setup, validation and pauses. The p95 and p99 estimates describe 16 sample means and provide limited information about the tail.

## Reproduction

Use the [training environment](../protocol.md). Run both boards with the same new output directory, setting `i=0` for AdamW and `i=1` for Muon plus AdamW. Keep checkpoints and caches local.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
work=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    python -P -m benchmarks.snapshot_masked_e128 "$i" 741 "$work/encoder$i.pt"
    job=(python -P -m benchmarks.qualify_masked_inference "$i" 741 "$work/encoder$i.pt" "$work/cache$i" --e128)
    "${job[@]}" "$work/maskedqual$i.cold.json"
    "${job[@]}" "$work/maskedqual$i.timed.json" --reload "$work/maskedqual$i.cold.json"
done
python -P -m benchmarks.report_masked_inference "$work" --e128
python -P -m pytest -q tests/test_masked_e128_inference.py tests/test_masked_inference.py tests/test_masked_routing.py
```

The report recomputes the paired ratios, checks the validation denominators, verifies the cold file digest and compares the timed input hashes across the two boards. The GPU comparator test checks every frozen MXFP8 plan against the saved-activation MXFP8 implementation on identical post-norm inputs and assignments.
