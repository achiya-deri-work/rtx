# Per-sample Sinkhorn with batch-wide hard balancing

The E32 bidirectional study now uses a 512-token soft transport and an 8,192-token hard pool. Both precisions share the same policy during training, validation and common MX readout. Use `--sinkhorn-scope batch` to replay the earlier control. The default of the public router is unchanged.

## Scopes and gradients

1. Compute affinities for all real tokens. View 16 consecutive samples of 512 rows as one flat matrix for the projection.
2. Run five log-space Sinkhorn iterations in FP32. Row reductions normalize over experts. Column reductions use only the 512 rows from the same sample. A column CTA addresses one sample's experts and caches its rows. A single grid covers the batch. E32 top four gives each expert a target mass of 64 per sample.
3. Pass all 8,192 rows of detached probabilities to the existing flat fused warp QB and repair. Each token gets four distinct experts. Each expert receives exactly 1,024 rows across the pool. The number from any one sample can vary. The gateway to the expert GEMMs retains the original expert-major shape.
4. Gather the selected log-transport entries, normalize within each token, and differentiate those weights. The hard assignment and repair stay detached. Editing another sample can change selected experts via pooled prices and repair. Holding hard choices fixed, the derivative of the transport with respect to scores in a different sample is zero.

The helper in [the fixed-length router](../../../../rtx/_routing_sequence.py) uses a configured schedule with tuning disabled. It requires complete samples and integral capacity across the whole pool. Fractional per-sample soft mass is allowed. This differs from the existing minimum integral subgroup policy used in the 303M study, as well as fully independent packed routing. No change applies to ragged `cu_seqlens` calls.

## Comparison

Follow the [batch-scope protocol](../protocol.md). All data, masks, initialization, optimizer choices, 1,500-step duration, precision schedules and validation points stay fixed. The baseline used the same board for each optimizer and the same seed order. The new training runs omit the independent ordered embedding and shared dW variants. The paired groups compare MXFP8 with NVFP4 within each routing scope. Batch versus sample throughput compares separate sessions and is descriptive.

Use the parent environment, including the TinyStories shard and separate per-board stack records. For each board run the following with fresh output paths.

```bash
base=docs/nvfp4_goal/masked_e32
export CUDA_VISIBLE_DEVICES="$gpu"
opt=adamw
screen="$base/maskstack0.json"
if (( gpu )); then
    opt=muon
    screen="$base/../quant_prep/e32_decoder/stack/stack1.json"
fi
for seed in 741 742 743; do
    order=()
    if (( (gpu + seed) % 2 )); then order=(--reverse); fi
    python -P -m benchmarks.compare_situ_e32_decoder "$out/mlm$seed$opt$gpu.json" \
        --tokens 8192 --control mx --opt "$opt" --registered --cached-router \
        --masked-bytes --sinkhorn-scope sample --seed "$seed" --repeats 93 \
        --stack "$screen" "${order[@]}"
done
```

Rebuild the tables with `python -m benchmarks.report_masked_scope "$out" --corpus training_data/tinystories-train-00000.byte_tokens.npy`. The report checks seeds, input and label hashes, model initialization, schedules, assignment geometry, optimizer and board identity against the earlier batch runs. It also verifies the precision timing ratios and rebuilds the masks from the local corpus.
