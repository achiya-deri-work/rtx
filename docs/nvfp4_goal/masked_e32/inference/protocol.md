# Bidirectional E32 inference protocol

Use the two seed-741 per-sample RMSNorm runs as the sources of trained NVFP4 parameters. Each uses six D512 blocks with QK RMSNorm, compact FP32 RoPE tables and bidirectional BF16 attention. Replay only the NVFP4 side on the original board. Require the same initialization, data and masks, registered adjoint counts, all 1,500 optimizer updates' loss, accuracy and unclipped gradient norm, and all five held-out scores before saving any weights. Restore the exact BF16 parameters and FP32 router values. Recompute the non-persistent expert maxima from the restored weights.

## Comparison

For each checkpoint use identical learned weights across three inference paths. Preserve the tied embedding and vocabulary head. Measure QKV, O, shared H512 and top-four H128 routed SiTU together. The BF16 reference runs ordinary matrix products. The two packed paths use `rtx.inference()` with extensive tuning. The NVFP4 snapshot enables inline SiTU and shared input candidates. The packed MXFP8 reference uses prequantized projection weights and frozen expert weights including the shared expert. None of the inference paths use a training optimizer.

Inputs use fixed lengths of 128 or 512. At 128, take the first 128 positions of each validation sequence **after** applying the original mask. Each sample keeps independent soft reductions over the actual sequence length. The whole batch shares one hard pool. Batch geometry can change which experts receive each token. Compare precision at the same batch geometry.

Use separate cold and restart processes. Check first and repeated calls, model storage, plan choices, eager hashes, winner records and tuning journal hashes across restarts. After restart, compile full graphs with Inductor and capture manually. Use 16 distinct inputs in each timed sample and require exact graph agreement with compiled logits on all 16 before and after timing. Eager and Inductor relative errors are recorded separately.

Time 16 samples per arm in four groups of eight, reversing order on GPU 1. Use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. Sample latency includes copying new input IDs and running the full model to logits. Compilation, tuning and accuracy measurement are outside the timing interval. Report the median of four within-group reference-to-NVFP4 latency ratios. Tail estimates have only 16 samples per arm. Score the original masked positions, excluding the mask class, with FP32 cross entropy and FP64 summation.

## Reproduction

Use the [training environment](../protocol.md), the same GPU UUID per optimizer and a new writable work directory. Choose `i=0` for AdamW or `i=1` for Muon with AdamW. Checkpoints and cache directories stay local.

```bash
export CUDA_VISIBLE_DEVICES="$i"
python -P -m benchmarks.snapshot_masked_e32 "$i" 741 "$work/bidi$i.pt"
job=(python -P -m benchmarks.qualify_masked_inference "$i" 741 "$work/bidi$i.pt" "$work/cache$i")
"${job[@]}" "$work/maskedqual$i.cold.json"
"${job[@]}" "$work/maskedqual$i.timed.json" --reload "$work/maskedqual$i.cold.json"
python -P -m benchmarks.report_masked_inference "$work" --boards "$i"
```

## Quota comparison and independent choice

Run after the timed pass, on the same device and cache. Both full-model schedules must reproduce the original graph's scores and all 16 cycle hashes. Compare a digest covering the logits for all 256 short samples before and after measuring each schedule. In the within-format raw timing rows the timer uses `nv` to mean the segmented candidate and `direct` for its reference. The format is in the `tokens` field. The numeric 128 rows compare formats under segmented quotas. The [quota table](quota.csv) expands these labels.

```bash
python -P -m benchmarks.compare_masked_quota "$i" "$work/bidi$i.pt" "$work/cache$i" \
    "$work/maskedqual$i.timed.json" "$work/shortquota$i.json"
tune=(python -P -m benchmarks.tune_masked_quota "$i" "$work/bidi$i.pt" "$work/quota-cache$i")
"${tune[@]}" "$work/shorttune$i.cold.json"
"${tune[@]}" "$work/shorttune$i.hot.json" --reload "$work/shorttune$i.cold.json"
python -P -m benchmarks.report_masked_inference "$work" --boards "$i"
```

The two-candidate search uses a separate empty cache. It times hard scheduling for four 128-token samples together, with 512 proposals per sample. It checks assignment equality before and after graph capture and verifies the same held input hash at restart. The threshold change is applied to the experimental E32 model. The result does not qualify a threshold for other expert counts or shapes.
