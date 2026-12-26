# Joint scale and rotation study

[Experiment](../../../../benchmarks/masked_situ_joint.py) · [Audit](../../../../benchmarks/report_situ_joint.py) · [Time comparison](../../../../benchmarks/clock_situ_joint.py) · [Tests](../../../../tests/test_situ_joint.py)

## Question and controls

The [D512 rotation sweep](../directions/gradients/tokens/README.md) found lower one-step discrepancies with shorter transforms. The [scale experiment](../rounding_width/README.md) found modest gains with nearest rounding. A factorial comparison tests whether changing both helps more than either change alone.

Use the existing 18.2M D512 and 96.8M D1024 bidirectional masked-byte encoders. They have six and eight blocks, respectively, and H1280 and H2560 SiTU feed-forward layers. All arms retain RMS prenorm, QK RMSNorm, FP32 RoPE, BF16 attention, the same initialization with two-sigma truncation and the same per-head Muon or AdamW recipes. The MXFP8 baseline switches QKV, O and both SiTU projections in both directions. All NVFP4 paths retain the same forward precision, including the quantized saved inputs, and NVFP4 for both dX and dW.

Each step uses 16 sequences of 512 positions, 77 masked bytes per sequence and 1,232 prediction targets. Use training seeds 741, 742 and 743 for both widths. AdamW runs on HOME GPU 0 and Muon with AdamW runs on GPU 1. Treat seeds as paired observations within an optimizer. Widths reuse the same data. Do not interpret them as six independent seeds.

## What the labels mean

| Code | SiTU backward scale rounding | Token mixing for dW |
|---|---|---|
| s16 | Stochastic | 16-token Hadamard, existing NVFP4 control |
| n16 | Nearest | 16-token Hadamard |
| s1, n1 | Stochastic, nearest respectively | Paired signs only |
| s2, n2 | Stochastic, nearest respectively | Two tokens, D512 only |
| s4, n4 | Stochastic, nearest respectively | Four tokens |

Both operands of each SiTU dW are signed on load. The token transform is orthogonal before quantization and uses the same signs on both operands. Span one preserves the signs while removing all mixing of different tokens. The scale group remains 16 values. The [CuTe specialization](../../../../benchmarks/situ_token_rotation.py) selects only the transposed token copies. All input gradients retain 16-wide rotation. The nearest rule changes the MS-EDEN corrected gradient scale rounding in **both** SiTU orientations. It uses a 0.5 threshold with ties toward the smaller scale. It leaves the activation partner's 4/6 fit, the gradient element encoding, the signs and all projection scale policies unchanged. The two factors therefore affect different operations.

Graph construction checks counts of all four affected SiTU producers, verifies that the compiler still handles scale draws inside the kernels and checks the captured graph is present. The test compares the fused draw policy against explicit arrays of 0.5, inspects forward and all returned gradients and checks RNG advancement on changed inputs. A second check at fixed nearest rounding requires identical forward and dX at all spans. This distinction matters because dX itself can change between nearest and stochastic rounding.

## What was reused

For each optimizer and seed, capture separate training graphs, run 12 warmup steps and time 16 windows of 32 complete updates each. Recompute the first 524 updates of MXFP8, standard NVFP4 and nearest at span 16. Require exact agreement with archived training loss, accuracy and pre-clip norms before reusing their full 1,500-step histories and validation scores. The D512 archive is the [gradient fit study](../directions/gradients/angle/README.md). D1024 uses the [rounding study](../rounding_width/README.md). D512 stochastic short-span scores come from the earlier [rotation sweep](../directions/gradients/tokens/README.md) and carry no fresh timing rows here.

All new combinations train independently from initialization through step 1,500. They must finish with finite histories, finite optimizer state and the same RNG position as the standard control. The native readout uses each arm's own forward. The common readout copies its parameters into the matching MXFP8 graph, evaluates them and restores the original weights. Both readouts cover 157,696 masked targets on the larger window. The smaller window contains 19,712 targets. Use native scores at steps 756, 1,128 and 1,500 for the three-check mean so the same checkpoints are available in every archive.

Within each seed and readout, write the loss at each setting as L(code). Report lower-is-better differences, their means and dispersion over seeds. For span j the interaction is

    [L(nj) − L(sj)] − [L(n16) − L(s16)].

Negative values mean the nearest rule helped more at the shorter span. Positive values mean it helped less. Check both individual changes against the combined path. A negative interaction alone does not establish the best absolute score.

## Throughput and matched time

Every pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or its complement. The four groups have four-second pauses. Each group uses the ratio of median wall times within the group. Invert the median candidate-to-MXFP8 time ratio across all 12 groups to get throughput relative to MXFP8. Timed intervals exclude compilation, setup, evaluation and pauses. Record incremental peak memory during setup. Phase events sample the final update in each window. Whole-update time averages all 32 updates and includes replay and host overhead. The phase totals need not equal the wall time.

For measured speed S within the seed, evaluate MXFP8 at 12 + ceil((t − 12) / S) updates for each of the three comparison steps t. Keep the schedule fixed. Replay its exact trajectory with the original batch stream and verify it against the entire 1,500-step archived history. Evaluate the larger window directly for the final comparison. Give MXFP8 up to one extra step by rounding up. Also compare against the latest of those final MXFP8 steps within each seed to show sensitivity to small timing differences. This estimates equal training time using the measured update rates. It excludes startup and assumes sustained speed after the interleaved period.

## Reproduce

Use the [HOME configuration](../directions/gradients/trace/protocol.md) and a fresh output directory. Run each optimizer on its designated device and issue the report command once both devices finish.

```bash
python -P -m benchmarks.masked_situ_joint "$opt" "$out" --width 512
python -P -m benchmarks.masked_situ_joint "$opt" "$out" --width 1024
python -P -m benchmarks.clock_situ_joint "$opt" "$out"
python -P -m benchmarks.report_situ_joint --root "$out"
python -P -m pytest -q tests/test_situ_joint.py
```

## Reading the gradient traces

The dashboard uses two kinds of comparison. The [global norms](norms.csv) come from the complete, independently trained models. Log the L2 norm of all gradients just before clipping at 1. Include the embedding and normalization parameters. Split steps into 1–64, 65–383 and 384–1,500. Report the mean of the three seed medians or p95s in each window. Count all updates above 1 and take the largest norm across all seeds for each configuration.

The [block measurements](blocks.csv) and the [stage measurements](../rounding_width/widths.csv) use separate, previously recorded replays of the **standard** NVFP4 path. They describe the divergence that motivated the training experiment. They cannot identify the precise direction of the new variants' updates. Read the original [D512](../directions/gradients/trace/protocol.md) and [D1024](../rounding_width/protocol.md) protocols for how each paired state was captured.

For each replay use the same state, forward and inputs. Compare standard NVFP4 backward to MXFP8 backward on the hidden matrices only. Pool squared norms and squared differences across logical matrices before computing a block’s relative L2 difference and norm ratio. Take medians across the 30 early observations through step 64 or the 33 late observations from step 384 onward. Each projection cell instead divides its squared difference by the total across all hidden matrices on that replay. Average the resulting fractions over observations so the cells sum to one. Shares depend on parameter count and update magnitude. A large share alone does not identify where changing precision improves validation loss.
