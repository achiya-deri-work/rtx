# SiTU channel rotation protocol

[Kernel specialization](../../../../../../benchmarks/situ_channel_rotation.py) · [Training](../../../../../../benchmarks/masked_situ_channels.py) · [Replays](../../../../../../benchmarks/trace_situ_channels.py) · [Audit](../../../../../../benchmarks/report_situ_channels.py) · [Tests](../../../../../../tests/test_situ_channel_rotation.py)

## Numerical contract

For the down projection, let Z be the GLU product, W the down weight and G the arriving loss gradient. Before quantization the hidden gradient is G W. The same identity applies to the gate/up input gradient with the corresponding derivative and weights. For an orthogonal transform R along the contracted channels,

    (G R) (Rᵀ W) = G W.

Apply paired random signs followed by a normalized Hadamard transform of span 1, 4 or 16. At span 1 only the signs remain. Keep the scale groups at 16 values and keep the signs, generator positions and stochastic scale draws paired. NVFP4 rounding can break the equality. The gradient uses the same MS-EDEN correction and the weight partner still decodes the saved forward operand and fits a 4/6 scale. All GEMMs and the forward are unchanged.

The CuTe specialization changes the existing producers in place during graph construction, with separate compile keys. It restores the original classes before replay. The two weight matrices of the interleaved gate/up projection retain their logical boundaries. Both dW pairs keep the token-axis rotation at span 16 except in the two marked rows. NVFP4 runs change no QKV or O projection rules.

| ID | Down dX channels | Gate/up dX channels | dW tokens | Comparison |
|---|---:|---:|---:|---|
| 16 | 16 | 16 | 16 | Standard NVFP4 |
| 1 | 16 | 16 | 1 | Prior token-only change |
| down | 1 | 16 | 16 | Input to SiTU derivative |
| gate | 16 | 1 | 16 | Output from SiTU backward |
| both | 1 | 1 | 16 | Both channel axes |
| four | 4 | 4 | 16 | Partial channel mixing |
| all | 1 | 1 | 1 | All four products use paired signs alone |

This is a numerical comparison. Timing cannot select a different quantization rule for the user. The existing schedules stay fixed. An explicit change would require repeatable training gains and independent validation at another width. The simpler alternative is to keep the same RHT16 for all products.

## Independent training

Reuse the [D512 token study](../tokens/protocol.md) configuration. Train all eight paths, including full MXFP8 linear projections, from initialization. Keep BF16 bidirectional attention, FP32 RoPE, RMS prenorm and QK RMSNorm. Use HOME 5090 GPU 0 for AdamW and GPU 1 for per-head Muon with AdamW on embeddings and normalization parameters. Both optimizers retain their existing recipe and global clip at 1. Seeds 741–743 each use 1,500 updates with 16 sequences of 512 bytes, giving 12,288,000 input bytes and 1,848,000 masked training targets per trajectory.

Replay the compiled training graph for 12 warmup steps and 16 windows of 93 updates. Within each seed use four groups with four-second gaps. Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement. Divide the two median wall times per group. Invert the median latency ratio across all 12 groups to get relative throughput. Exclude graph construction, tuning, validation and pauses. Report the incremental allocation peak during setup. The timing windows include optimizer work and fresh weight preparation. Phase events cover each window’s final update.

Require exact agreement of all 1,500 loss, accuracy and pre-clip norm triples for MXFP8, standard NVFP4 and the prior signs-only dW path against the original study. Check validation at 12, 384, 756, 1,128 and 1,500 updates on 19,712 masked targets and at the endpoint on 157,696 separate targets. Evaluate the endpoint in the native forward and in a shared MXFP8 forward. Check RNG progression and finite optimizer state. The time comparison scores MXFP8 at 12 + ceil(1,488 / S) steps, where S is each paired measured speed within its seed. Replay the MXFP8 trajectory exactly and evaluate the larger window. This estimates steady training at equal time, excluding setup.

## Matched-state gradient comparisons

Recreate the [reference trajectory](../trace/protocol.md) with standard NVFP4. At 25 sampled steps per seed, reload the same pre-update weights and optimizer state, batch, RNG and forward. Compare all seven NVFP4 backward policies to MXFP8 backward on this NVFP4 forward. The first update of each policy must reproduce its independent training run. The standard trace must match the previous step, block, head and optimizer measurements exactly. Require all policies to preserve exact incoming loss and accuracy and the same pre-update masters. Changing only dW token mixing must preserve all raw QKV and O gradients. When dW is unchanged, require identical raw down gradients in the final block. Changing only gate/up dX also preserves its local weight gradients in that block.

Each NPZ stores sample, policy, stage, block, logical matrix and metric. Metrics are squared reference norm, squared candidate norm, squared difference and the three corresponding absolute maxima. Sum energies before taking L2 ratios. Report medians over 30 early observations through step 64 and 33 late observations from step 384 onward, along with paired counts closer to MXFP8 backward. A spike means an individual V head's raw gradient norm exceeds 1.10 times the reference. These repeated measurements share three training trajectories. They do not establish causality for the loss gap.

## Reproduction

Use the [HOME environment](../trace/protocol.md). Set opt to adamw or muon on the respective GPU and select a fresh shared output directory. Run the first two commands once per optimizer. Run the audit after both finish.

```bash
python -P -m benchmarks.masked_situ_channels "$opt" "$out"
python -P -m benchmarks.trace_situ_channels "$opt" "$out"
python -P -m benchmarks.report_situ_channels --root "$out"
python -P -m pytest -q tests/test_situ_channel_rotation.py
```
