# SiTU token rotation experiment

[CuTe specialization](../../../../../../benchmarks/situ_token_rotation.py) · [Training](../../../../../../benchmarks/masked_situ_tokens.py) · [Matched replay](../../../../../../benchmarks/trace_situ_tokens.py) · [Report](../../../../../../benchmarks/report_situ_tokens.py) · [Tests](../../../../../../tests/test_situ_token_rotation.py)

## What changes

For each dense SiTU weight gradient, write the unquantized product as Gᵀ X. Down uses the incoming output gradient and the gated activation. Gate and up use their corresponding preactivation gradients and the same MLP input. Let R be a random diagonal sign flip followed by a block diagonal orthonormal Hadamard transform. The signs repeat every 128 tokens and the blocks contain 1, 2, 4, 8 or 16 consecutive tokens.

    (R G)ᵀ (R X) = Gᵀ Rᵀ R X = Gᵀ X

The equality holds in exact arithmetic before quantization. Span 1 applies paired signs without mixing tokens. At span 4 there are four transforms inside one NVFP4 scale group. Every variant still shares one scale per 16 values. The gradient packer uses the MS-EDEN correction with stochastic E4M3 scales. The activation partner decodes its original forward payload and chooses between the same two 4/6 fits after rotation. No variant saves extra BF16 activations.

The experiment specializes the transposed output of the dual gradient producer, the transposed gate/up derivatives and the second operand of both paired preparation kernels. These branches already apply signs during the load. The first operand prepares the weight for dX. It and the ordinary gradient orientation retain the original 16-value transform. The span is part of the CuTe compilation key. The test harness replaces constructors in one process through CUDA graph capture. It counts each affected producer, restores the originals before timed replay and leaves attention and the library API unchanged.

## Training and timing

Repeat the [D512 masked-byte study](../angle/protocol.md) on HOME RTX 5090 GPU 0 for AdamW and GPU 1 for Muon with AdamW. Use seeds 741, 742 and 743. There are six blocks of width 512 and SiTU width 1,280 with RMS prenorm, QK RMSNorm, FP32 RoPE and BF16 bidirectional attention. Each update has 16 sequences of 512 bytes and 1,232 targets. The MXFP8 control changes QKV, O and both SiTU linears in both directions. The five NVFP4 graphs use the same paired eviction plan and inline scale rounding. Only SiTU dW token rotation changes. The span-16 and MXFP8 histories must exactly reproduce all 1,500 archived updates.

Compare complete training updates including the optimizer and replay the same data in the same order for every arm. After 12 updates to warm up each graph, take four groups of four 93-update intervals per arm, with four-second pauses between groups. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement. Within each group take the median time for each arm. Across all 12 seed and group pairs, invert the median candidate-to-control time ratio. Report wall and device timing separately. Timing excludes setup, validation and pauses. Setup peak allocation is incremental while creating each arm.

Use the separate 157,696-target window for final native and common MXFP8 evaluation. The common readout holds forward evaluation precision fixed across learned parameter sets. The smaller 19,712-target window is measured at 12, 384, 756, 1,128 and 1,500 updates. Lower loss in nats per masked byte is better. Deltas subtract the span-16 score in the same seed. Each format has three seeds on one shard. The variants are correlated and this is an exploratory comparison.

## Matched training time

[Clock replay](../../../../../../benchmarks/clock_situ_tokens.py) reuses the original batches and optimizer schedule. For each seed and span, use its measured paired training speed S over MXFP8 and compare NVFP4 at step 1,500 with MXFP8 at step 12 + ceil(1,488 / S). Both sides start after the same 12 warmup updates. This gives MXFP8 up to one extra update. Replay the actual MXFP8 history to each resulting step, checking loss, accuracy and pre-clip norm against the original history throughout. Evaluate directly on 157,696 held-out targets. At 1,500 steps the MXFP8 evaluation must reproduce exactly.

These are estimates from paired timings. For sensitivity to small timing changes, also compare every span in a seed to the same MXFP8 score at the largest of the five step budgets. These comparisons hold the schedule and data order fixed. They do not optimize the MXFP8 learning-rate schedule for a shorter run.

## Directional checks

Replay 16 updates per seed on the span-16 trajectory with the same pre-update weights, optimizer states, training batch and random draws for every span. The two controls use MXFP8 dW. One also uses MXFP8 dX and serves as the backward reference. The other keeps NVFP4 dX and isolates the local dW change. All forwards stay NVFP4. Require exact equality of raw QKV, O and tied embedding gradients across the five spans. Check each graph's first step against its own full training history. The standard span must reproduce the earlier [SiTU spectrum](../spectrum/protocol.md).

Each NPZ stores update, span, stage, quantity, matrix and band in that order. The four quantities are squared norms of the reference, candidate, difference from reference, and difference from the local dW control. There are 18 SiTU matrices and eight bands. Use the same reference Nesterov basis for all Muon comparisons and the same reference first-moment basis for AdamW. The CSV pools energies over the indicated matrices before taking each ratio and reports the median of the 33 observations from step 384 onward. The tail metric divides the discrepancy norm in directions 129–512 by that of span 16 in the same directions. The local metric divides discrepancies against the local dW control. These are matched-state diagnostics, distinct from accumulated loss differences.

## Reproduce

Use the [gradient replay environment](../trace/protocol.md) from the repository root. Set out to a new directory. Repeat the first three commands for each optimizer on its corresponding device. Run the report after both devices finish.

```bash
python -P -m benchmarks.masked_situ_tokens "$opt" "$out"
python -P -m benchmarks.trace_situ_tokens "$opt" "$out"
python -P -m benchmarks.clock_situ_tokens "$opt" "$out"
python -P -m benchmarks.report_situ_tokens --root "$out"
python -P -m pytest -q tests/test_situ_token_rotation.py
```
