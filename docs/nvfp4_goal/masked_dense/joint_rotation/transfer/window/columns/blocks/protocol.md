# Protocol for block-level O input gradients

[Results](README.md) · [Interactive comparisons](index.html) · [Earlier packing study](../README.md)

## Scope

Use HOME RTX 5090 GPU 0 for AdamW and GPU 1 for the fixed grouped Muon plus AdamW recipe. The models are six-block, width-512 bidirectional masked-byte encoders with hidden size 1,280 in the SiTU MLPs. Each block has eight attention heads of width 64, BF16 attention, FP32 rotary tables, RMS prenorm and QK RMSNorm. Inputs contain 16 sequences of 512 tokens. Each update supervises exactly 1,232 hidden bytes. The LM head shares the token embedding.

For attention output A and projection Y = A Wᵀ the intervention computes dA = dY W using MXFP8. Every NVFP4 arm keeps the original O forward, dW, QKV and SiTU policy. Inputs, weights and returned gradients at the projection boundary are BF16. Both operands for dA are packed with one E8M0 scale per 32 elements along the contraction axis. The [single-orientation dW pack](../protocol.md) retains the original NVFP4 token-axis draws. Neither optimizer changes. The complete MXFP8 control uses the archived tuned linear and SiTU plans.

## Selecting blocks

1. Start with training seeds 751–753. Match initialization, masked inputs, compiled graph, update count, optimizer state and RNG against the [earlier experiment](../../protocol.md). Save the state after 12 ordinary NVFP4 updates. Block numbering in reports runs from 1 at the embedding side to 6 by the head. Bit zero represents block 1.
2. Restore that state for every one of 64 masks. A single diagnostic CUDA graph calculates both local dA products at each projection from the same upstream gradient. A device switch chooses the result per block. The dW computation is shared. Never use the diagnostic graph to assess throughput.
3. Advance each branch through update 160. Evaluate the same 19,712 development targets after updates 64, 100, 150 and 160. The empty and full masks must reproduce the two archived histories and scores. Rerun the empty mask after all branches to catch state leaks. All branches must have finite losses, norms and optimizer tensors, identical first forward readings and the same final RNG position.
4. For each mask, average the reduction in validation loss from the empty mask across checkpoints 100, 150 and 160 and all three seeds. Each checkpoint and each seed has equal weight. Select the best pair unless the best single block retains at least 90% of its gain. Only the one- and two-block candidates are eligible for the smaller intervention. The six-block comparison is always included. The pair is frozen per optimizer before running fresh seeds. The leave-one-out calculation repeats selection on two seeds at a time and scores the omitted seed.
5. For each block, compute the Shapley value by averaging the change on adding the block over all possible insertion orders. A context containing k of the other five blocks has weight 1 / (6 × C(5,k)). Contributions sum to the all-block loss reduction. Pair interaction is the joint gain minus both individual gains, measured with no other blocks switched and averaged separately over all 16 other contexts. These are empirical effects on the short training trajectory. They do not imply a causal mechanism in other models.

## Confirmation

Use new weight and training-mask seeds 911–913, with the same underlying training bytes and 12,288,000 input positions per model. The final 315,392-target evaluation uses 256 batches at the three-quarter point of the shard with mask seed 23911. It is disjoint from training, development and the prior quarter- and midpoint evaluations. The same final evaluation inputs are used across optimizers, seeds and policies. Each NVFP4 model is evaluated in its native arithmetic and by loading its learned weights into the same MXFP8 evaluator, followed by restoration and verification of the control model.

All four policies train to 1,500 updates. The intervention arms start from the standard NVFP4 model and optimizer state after update 12. Only the specified layers call the mixed kernel during updates 13–160. The Inductor pass must transform exactly the selected number of O backward calls. At update 160, copy the state, including optimizer tensors, RNG and replay counters, into ordinary NVFP4 graphs. Check that the transfer preserves the development score. For seed 911 on each optimizer, independently replay both arms in the dynamic diagnostic graph. Require exact equality of the complete histories, parameters, optimizer tensors and RNG at the switch.

Timing covers whole updates, including optimizer work. Within each group every pair follows ABBABAAB or its complement. Reverse assignment between groups one and two and again between groups three and four, alternating the starting order across seeds and optimizers. Leave four seconds between groups. The four groups end at updates 160, 607, 1054 and 1500. Each arm contributes four windows per group. The first group measures the entire active interval, with 37 updates per window. Each later window contains 111 or 112 updates. The phase times sample the last update of each window.

For each group divide median MXFP8 update time by the candidate median. Aggregate as the reciprocal median of candidate-to-MXFP8 latency ratios. Every group must reach 1.25× on both wall and GPU clocks. The total wall metric sums all 1,488 timed updates plus the measured state handoff and takes the median ratio over seeds. It excludes graph setup, initial 12 updates, explicit garbage collection and validation. Setup memory is incremental peak allocation while constructing each graph alongside the others. These numbers do not estimate the peak memory of a single standalone job.

## Reproduction

Use the same [environment and reference records](../protocol.md). The frozen training script reads the selection files under this report's directory. The commands verify regenerated selection inputs against them before timing. Use separate output directories for each experiment.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
root=docs/nvfp4_goal/masked_dense/joint_rotation/transfer/window/columns/blocks
for gpu in 0 1; do
    export CUDA_VISIBLE_DEVICES=$gpu
    opt=adamw
    if [ "$gpu" = 1 ]; then opt=muon; fi
    python -P -m benchmarks.screen_output_blocks "$opt" "$out"
    for seed in 751 752 753; do
        cmp "$out/$opt$seed.json" "$root/$opt$seed.json"
    done
    python -P -m benchmarks.confirm_output_blocks "$opt" "$out/confirm"
done
python -P -m benchmarks.report_output_blocks "$out"
python -P -m benchmarks.report_output_block_transfer "$out"
python -P -m pytest -q tests/test_output_blocks.py
```

[Diagnostic graph](../../../../../../../../benchmarks/screen_output_blocks.py) · [Attribution and selection](../../../../../../../../benchmarks/report_output_blocks.py) · [Static mixed training](../../../../../../../../benchmarks/confirm_output_blocks.py) · [Confirmation audit](../../../../../../../../benchmarks/report_output_block_transfer.py) · [Tests](../../../../../../../../tests/test_output_blocks.py)

## Reading the files

The screen CSVs use positive values for a reduction in loss. The interactive view shows the candidate value minus its control, so a negative delta there means improvement. Every cell represents a measured combination. Selecting a different mask in the explorer changes only the short-run analysis. The table at the top always uses the frozen policies on fresh seeds.

In the confirmation CSVs, `s16` denotes the standard NVFP4 training path, `six` switches all O projections and `subset` switches only the selected pair. Only the first timing group uses the mixed derivative. The all-group speed can therefore conceal an active-window miss. The MXFP8 reference has speed 1 by definition. Its pass count is not applicable.

[Development checks](checks.csv) use 19,712 targets each. [Final scores](seeds.csv) use the separate 315,392-target window. Training norms are the global gradients before clipping. The maximum is taken separately for each trajectory over steps 13–160, then averaged over seeds. The total wall ratio includes the state copy. Incremental setup peaks and copy time are in the seed table. [All timing windows](windows.csv) include any observed host delay.
