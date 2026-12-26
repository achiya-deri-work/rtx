# Fixed-QK stabilization study

Use the [per-sample training protocol](../per_sample/protocol.md) with the same optimizer recipes, seeds, trainable matrices, 512-token sample reductions, batch-wide hard assignments and held-out masks. The six D512 blocks all keep QK RMSNorm, FP32 compact rotary tables and bidirectional BF16 SDPA. The standard model uses two prenorms per block, each with its own learned channel gains. Final RMSNorm, embeddings, branch output initialization, optimizer and clipping are unchanged. No normalization change applies to the logits.

Each intervention is applied independently to both the MXFP8 and NVFP4 models after initial weight creation. The E32 harness records the parameter digest before and after installation. The baseline uses RMSNorm and has no sink.

| Intervention | Change from baseline |
|---|---|
| TanhNorm | Each prenorm returns `gain * x * tanh(r) / r`. Compute `r` per token as the square root of the mean square clamped below at 1e-20. This gives the continuous limit at zero. |
| Derf | Each prenorm returns `gain * erf(alpha * x + shift) + bias`. Learn one alpha and shift per module and a bias per channel. Start at 0.5, zero and zero. |
| DyT | Each prenorm returns `gain * tanh(alpha * x) + bias`. Learn one alpha per module and a bias per channel. Start at 0.5 and zero. |
| Sink | Keep both RMSNorms. Append one zero K and V after QK normalization and rotation. All real queries receive an extra logit of zero. No query or routing row is added. |

Norm calculations use FP32 internally and return BF16 to the low-precision projections. The additional Derf and DyT parameters use AdamW in both optimizer recipes. The sink comparison uses an extra SDPA column, so its timings include the non-square attention shape.

## Interpretation

In [the summary](summary.csv), `nv_change` compares the NVFP4 model to NVFP4 RMSNorm on matched inputs. Negative values mean lower loss. `interaction` is the intervention's (NVFP4 minus MXFP8) loss gap minus the matching RMSNorm gap. A negative interaction by itself can reflect a worse MXFP8 reference. Inspect both columns. The common readout evaluates each pair through its own MXFP8 path with the variant intact. Accuracy changes are in percentage points.

The timing table records elapsed updates, setup memory, phase measurements and clipping. The change of normalization can change gradients and the frequency of clipping. We keep the same global clip of 1 in every arm. Timing groups, seeds and checkpoints serve different purposes. Repeated measurements within one trajectory do not give independent replications of learning.

## Reproduce

Follow the [per-sample commands](../per_sample/protocol.md) once for each variant, using `--stabilization "$variant"` and the output path `"$out/stab-$opt-$variant-$seed.json"`. Variant names are `tanhnorm`, `derf`, `dyt` and `sink`. Use the archived per-sample RMSNorm controls. Run the report with the exact seeds represented in the output directory.

```bash
python -m benchmarks.report_masked_stabilization "$out" --seeds 741 \
    --corpus training_data/tinystories-train-00000.byte_tokens.npy
```

For the sink follow-up include seeds 742 and 743 and run `python -m benchmarks.report_masked_stabilization "$out" --variants sink --corpus training_data/tinystories-train-00000.byte_tokens.npy`. The sink-only summary uses all three seeds and separate CSV filenames.
