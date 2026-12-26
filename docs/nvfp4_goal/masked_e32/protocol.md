# Balanced E32 masked-byte study

The earlier [routing audit](../quant_prep/e32_decoder/stack/profile/README.md) found that global balancing exposes later positions in next-byte training. Here every attention layer is bidirectional and the score only covers hidden symbols. The network may use any visible token in the balancing pool. This does not test incremental decoding.

## Matched comparisons

- Six D512 pre-RMSNorm blocks with eight 64-wide heads, QK RMSNorm, FP32 RoPE tables and BF16 SDPA. Each MLP contains a shared H512 SiTU and 32 routed H128 SiTUs with four experts per token. A single 8,192-token FP32 router pool uses cached Sinkhorn columns, fused quota selection and exact repair. Every expert has 1,024 slots. This is the same balancing policy in both arms.
- MXFP8 or NVFP4 for attention projections and both SiTU branches, including backward products. BF16 model parameters and FP32 masters. Routed NVFP4 uses current optimizer maxima and packs during forward. Both arms use the same tied embedding and vocabulary head, 0.02 initialization truncated at two standard deviations, depth-scaled residual projections and no sink. The extra mask row adds 512 parameters to the original E32 model.
- AdamW on HOME GPU 0. Muon for expert, shared and attention matrices with AdamW for remaining parameters on GPU 1. Preserve the existing optimizer rules and global clip of 1. The two cards use independent 8K stack screens. Compare precision within each optimizer. The study cannot isolate differences between the cards and optimizers.
- Seeds 741–743 change initialization and training masks. The first 12,288,000 TinyStories positions have a fixed order. Hold out the last 131,072 positions, with the same validation mask across all runs. Sample 77 of 512 positions uniformly without replacement per sequence, ignoring content. ID 256 separates documents. ID 257 replaces every selected position and is excluded from softmax. There are 1,232 scored positions per update and 19,712 per validation. A batch contains 16 sequences. Targets never enter the model forward.
- Each arm trains for 1,500 updates. After 12 warmups, four alternating groups of eight samples use 93 consecutive updates per sample. The order is ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Reverse the order by seed and card. Timed samples cover input copy, full compiled graph training, clipping and optimizer operations. Exclude compilation, offline corruption, evaluation and gaps. Setup memory is incremental peak allocation over the prior resident tensors. Inline phases sample the last update of each window.
- At 12, 384, 756, 1,128 and 1,500 updates score native loss and accuracy on the same withheld targets. Also copy NVFP4-trained parameters into the MXFP8 model for a common readout, restore its weights and require the original validation to reproduce exactly. No optimizer update occurs during evaluation.
- Report end-of-run and mean of the final two evaluations. Use paired per-seed differences for quality. Positive loss and negative accuracy differences favor MXFP8. Throughput ratios use the paired latency groups and remain descriptive. No equivalence margin is assumed for this task.

## Reproduction

Use the environment in the [E32 protocol](../quant_prep/e32_decoder/stack/README.md) with a local TinyStories byte-token shard. Select a matching 8K tuning record for each board or generate one with `benchmarks.tune_e32_stack`. The archived records bind to board UUID and Torch build. Run each board separately from the repo root with a new output directory.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="$gpu"
opt=adamw
if (( gpu )); then opt=muon; fi
for seed in 741 742 743; do
    order=()
    if (( (gpu + seed) % 2 )); then order=(--reverse); fi
    python -P -m benchmarks.compare_situ_e32_decoder "$out/mlm$seed$opt$gpu.json" \
        --tokens 8192 --control mx --opt "$opt" --registered --cached-router \
        --masked-bytes --sinkhorn-scope batch --seed "$seed" --repeats 93 --stack "$screen" "${order[@]}"
done
```

Rebuild the tables and check the data and label hashes from the repo root with
`python -m benchmarks.report_e32_masked docs/nvfp4_goal/masked_e32 --corpus training_data/tinystories-train-00000.byte_tokens.npy`.
A fresh run can supply a different result directory and `--screens GPU0_JSON GPU1_JSON`. Omit the corpus option for archive-only verification.
