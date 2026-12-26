# D512 local SiTU weight gradients and scale rounding

[Local derivative selection](../../../../../../benchmarks/masked_situ_local_dw.py) · [Independent scale thresholds](../../../../../../benchmarks/masked_situ_round_axes.py) · [Matched-state replay](../../../../../../benchmarks/trace_situ_local_dw.py) · [Audit](../../../../../../benchmarks/report_situ_local_dw.py) · [Tests](../../../../../../tests/test_situ_local_dw.py)

## Controlled training

The model is the [six-block dense encoder](../../../protocol.md) with 512 channels, H1280 SiTU, eight 64-channel attention heads, bidirectional BF16 attention, FP32 RoPE tables, RMS prenorm and QK RMSNorm. Every training arm uses the same optimizer settings for its recipe. AdamW runs on HOME RTX 5090 GPU 0. GPU 1 runs grouped Muon for hidden weights and AdamW for the other parameters. Muon treats gate and up separately and uses per-head Q, K and V. Both recipes use global gradient clipping at 1. Device differences can affect comparisons across optimizers.

Use seeds 741–743, identical token windows with seed-dependent masking, and 1,500 updates of 16 sequences of length 512. Each update uses 1,232 masked targets. Evaluate the same 19,712 targets at steps 12, 384, 756, 1,128 and 1,500. The primary comparison is the last checkpoint on 157,696 separate masked targets, with native evaluation and also a common MXFP8 readout of the same weights. Report nats per masked target, paired deltas from NVFP4, sample standard deviation across the three deltas and number of improvements. The same seeds are used for both studies. Repeated controls check reproducibility and timing, without increasing the number of independent seeds.

In both studies, arm mx uses MXFP8 dynamic QKV, O, gate/up and down in forward and backward. Arm 16 uses NVFP4 for all four, with the usual paired random signs, length-16 Hadamard transforms and stochastic gradient scale rounding. All NVFP4 arms preserve forward, the outer factors, BF16 gradient outputs, the QKV and O gradient rules, core attention, and optimizer. At fixed state, changing weight gradients can alter the global clipping coefficient even when the incoming gradients match.

## Local weight-gradient intervention

In the local directory, first switches blocks 1–2 counting from the input, middle switches 3–4, last switches 5–6 and all switches 1–6. At those sites, evaluate the ordinary MXFP8 SiTU sublayer on the same input, weights and arriving gradient. Return the NVFP4 output and input derivative. Use only the MXFP8 gate, up and down weight derivatives. In particular, this changes the local preactivation used by the derivative. The intervention includes recomputation and duplicate derivative work. Its cost is the cost of this experiment. It cannot predict the cost of a single-pass implementation.

## NVFP4 rounding intervention

In the axes directory, preserve the actual NVFP4 preactivation and all NVFP4 GEMMs. The two gradient packers apply MS-EDEN before reducing the corrected block scales to E4M3. Replace the uniform threshold in the existing scale-rounding kernel by 0.5 on selected sides. Ties choose the smaller scale. Leave the paired partner's 4/6 fit and the other side's Philox counters unchanged. This adds no launches. The Inductor pass checks all 12 site indices in reverse block order.

- dw changes both weight-gradient operands carrying derivatives in each block. These are the column-oriented copies of incoming dY and the gate/up derivative.
- dx changes the row-oriented copies used for the hidden gradient and the returned input gradient. The hidden gradient also enters gate/up dW.
- both applies both choices throughout. Its history must reproduce the [previous all-nearest study](../streams/README.md).
- first_dw and last_dw apply dw to blocks 1–2 and 5–6, respectively.

## Timing and validation

Compile full graphs and measure CUDA graph replay including the optimizer, masks and fresh weights. After 12 warmup steps each sample is 93 contiguous updates. Each pair sees ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement with four seconds between groups. Record the wall and GPU times, with phase events sampling the final update in each window. Each speed is the reciprocal of the median of 12 candidate-to-control ratios, computed from within-group medians. Allocation peaks are incremental during setup in a process holding multiple graphs. Compilation, evaluation and the four-second gaps are outside the timings.

For the fused rounding study, estimate progress at the same training time. For each seed, take the paired speed S over its four groups. Replay the MXFP8 training trajectory and score the separate large window at 12 + ceil(1,488 / S) steps. Require every step and the 1,500-update endpoint to match the recorded MXFP8 run. This estimates a steady training budget under the original schedule. It excludes setup, and the shorter trajectory has not reached the end of its learning-rate schedule. Also compare against the slowest NVFP4 arm's time budget to check sensitivity to small timing changes.

Require the control initial weights, training stream, validation data, per-step loss, accuracy, pre-clip norm, held-out scores, RNG advancement and common readout to agree with archived results. Check finite optimizer states at the endpoint. The all-block Muon local dW intervention must match all 1,500 steps of the [earlier SiTU study](../roles/README.md). The analysis keeps the two control sets separate for timing.

At the same 25 sampled steps as the [gradient trace](../trace/protocol.md), replay each intervention from the native NVFP4 trajectory. Hold the batch, pre-update weights, optimizer tensors and random state fixed. The reference is MXFP8 backward on the same NVFP4 forward. Check every arm's first step against its independent run and the unchanged gradient paths against each other. For local dW the selected raw SiTU gradients must match the archived MXFP8 weight-derivative comparison exactly, with every other raw projection gradient unchanged. Apply clipping and run each optimizer step independently. Verify Muon's BF16 solver against actual master deltas. Each relative error pools squared entries before taking the square root, then takes the median across observations. Early covers steps 1–64 and late covers 384–1,500. Counts of states describe repeated samples of three trajectories.

In [replay.csv](replay.csv), cosine is the median alignment after concatenating the selected weights for each observation. For reference u and alternative v, decompose the squared distance as

\[
\lVert v-u\rVert^2=(\lVert v\rVert-\lVert u\rVert)^2+2\lVert v\rVert\lVert u\rVert(1-\cos\theta).
\]

The column `norm_share` divides the sum of the first term across observations by the sum of squared distances. A blank indicates exact agreement. This measures magnitude for the selected group as a whole. Changes in relative length between components of the group also change the concatenated direction. The projection and block selectors allow finer comparisons. MXFP8 is a comparison path with its own quantization error.

## Reproduction

Use the [HOME training environment](../trace/protocol.md) with the same training shard and a fresh output directory. Set opt to adamw on GPU 0 and muon on GPU 1. Run the first three commands for each optimizer. Then run the last two from the repository root.

```bash
python -P -m benchmarks.masked_situ_local_dw "$opt" "$out/local"
python -P -m benchmarks.masked_situ_round_axes "$opt" "$out/axes"
python -P -m benchmarks.trace_situ_local_dw "$opt" "$out"
python -P -m benchmarks.report_situ_local_dw --root "$out"
python -P -m pytest -q tests/test_situ_local_dw.py
```
