# Trained MoE prefill protocol

Use the two original HOME setup checkpoints, MoE82 Muon seeds 712 and 711 on GPUs 0 and 1 respectively. Each card compares all arms with identical weights and inputs from its own checkpoint. Do not compare absolute losses across cards to infer a precision effect.

| Arm | QKV and O | Routed SiTU | Shared SiTU |
|---|---|---|---|
| nv | NVFP4 | NVFP4 | NVFP4 |
| mx | MXFP8 | MXFP8 | MXFP8 |
| hybrid | MXFP8 | NVFP4 | NVFP4 |
| bf16 | BF16 | BF16 | BF16 |

Keep the BF16 attention core, normalization, embeddings, LM head and learned balanced router. Measure token IDs to logits with the original single flat pool across the batch, six layers, top four of 32 H128 experts, one H768 shared expert. With 128, 512 or 8,192 tokens, each expert receives 16, 64 or 1,024 live slots. The smallest two sizes still incur padding in the low-precision implementations. This is batched prefill. One routing decision can depend on other positions in the pool. These measurements do not establish incremental decoding behavior.

The BF16 arm is the compiled training reference with gathered token rows and batched products. It does not claim to be the fastest available BF16 implementation. The packed MXFP8 control uses the same frozen projection search as the earlier hybrid, the existing packed expert bank, and a benchmark-only prepacked shared expert with a fused SiTU epilogue. Only the weight pack moves out of the shared expert forward. The Cartesian search spans three shared tiles and two routed gate vector widths. Check each against the training SiTU kernels with matched inputs and assignment. The NVFP4 arm uses the existing inference snapshot with its own search space. Use the extensive policy on both sides. Separate packing and initial calls from replay.

## Checks

1. Check the original training recipe ID and checkpoint writer, hash of the archived training log, tensor hashes, board, token order and initialization. The current decoder regenerates RoPE tables on casting. Require archived eager logits fingerprints for NVFP4 and the earlier hybrid on every shape and the archived full validation metrics on the 8K shape.
2. Compare the packed MXFP8 shared expert against dynamic MXFP8 with matching projection weights. Include all three tiles and input lengths and changed-input replay. Compare complete outputs of all six combinations on the first block's expert bank.
3. Capture static fullgraph compilation with Inductor CUDA Graphs off. Wrap each whole model in an explicit graph and check exact replay against the compiled callable on two different held-out batches. Record differences from eager, including compiled held-out scores at 8K. Recheck outputs after timing. Keep these results separate from exact eager equivalence.
4. Alternate the complete models on each board using ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. Reverse labels on the second board. Rotate test order within each group. Each of sixteen samples per arm averages sixteen consecutive replays. Report median, p95 and p99, and the median of four group latency ratios. Time only with exclusive access.

[Earlier eager quality checks](../README.md) · [Training matrix](../../../matrix/README.md)

## Running the benchmark

Use the checkpoint files and separate caches from the [transfer study](../README.md) in a private working directory. Set `storage` to the directory containing the trained weights. The two checkpoints come from the matrix recipe before the RoPE regeneration change. The prefill worker validates the archived writer and recipe separately from its own source digest. It constructs the current model and compares its data hashes, visible weights and archived outputs. The smallest training comparator pads the H128 expert's 16 live rows to 32 to support saved preactivations. Timing uses the packed inference implementation directly.

Use a fresh results checkout without prefill JSON to avoid overwriting evidence. Copy each original cache once to isolate any new tuning records. Run the following once per board, setting `i` to its HOME index, 0 or 1. The timing worker requires an otherwise idle GPU. Set the CUDA device before importing Torch.

```bash
export CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
test ! -e "$storage/prefill-cache$i" && cp -a "$storage/transfer-cache$i" "$storage/prefill-cache$i"
python -m pytest -q tests/test_frozen_mx_shared.py tests/test_trained_moe_prefill.py
python -m benchmarks.trained_moe_prefill "$storage" --shard "$i" --check
python -m benchmarks.trained_moe_prefill "$storage" --shard "$i"
```

After both complete, run `python -m benchmarks.report_trained_moe_prefill`. The checks verify group orders, sample counts and reported ratios. The earlier cache supplies the existing snapshot plans. The full MXFP8 bank uses its own inference search. Setup includes preparation, first forwards and static compilation separately. Process and compiler caches can affect setup costs. These times are specific to this measurement order.

## Small-pool follow-up

Run the following with the same environment and the populated per-board cache, once per board. Keep the original prefill records. The trace and comparison scripts refuse to overwrite their raw outputs.

```bash
python -m benchmarks.trace_trained_moe "$storage" --shard "$i"
python -m benchmarks.compare_trained_quota "$storage" --shard "$i"
```

After both boards finish, run `python -m benchmarks.report_trained_quota`. It verifies the source fingerprints, checkpoints, router configuration, recorded logits and timing orders. The trace script's unused local names changed after capture. The report accepts both spellings.

Profile 12 replays per model and length after ten warmups. Kernel totals from the profiler are diagnostic. Use the unprofiled event experiment for latency. The graph uses conditional repair, so the kernel counts can vary with input and precision.

The original configuration selects direct repair at 512 assignments. Lower the threshold from 1,024 to 512 to exercise the existing segmented repair at that size. Leave quota caching, threads, learned routing, precision plans and checkpoints alone. Compare eight held-out inputs independently. Require identical compiled logits within each format before and after timing. Use the four paired groups above for each input, including the device copy of 128 token IDs on both sides. The raw timing helper calls the candidate `nv` for historical reasons, including the MXFP8 routing comparison. Use the explicit candidate and baseline columns in [quota.csv](quota.csv). Each latency summary takes the median of eight input medians. Each speedup takes the median of eight per-input paired speedups.
