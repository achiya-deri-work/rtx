# Delaying the NVFP4 expert weight maximum by one update

**AdamW passed the original quality limits. Muon still missed both.** No bank exhausted the available upper range. On Muon all three seeds gave slightly higher late loss with the delayed recipe. AdamW improved in two seeds, with substantial variation across seeds.

The [protocol](protocol.md) changes the common outer scale of each routed weight bank from its current peak divided by 1536 to its previous peak divided by 768. The factor of two adds headroom and shifts the exponent of normal E4M3 scales. Both packs still fit each directional 1×16 block from the latest weights using 4/6. The experiment measures the combined policy. It cannot separate the extra headroom from the one-update lag. The training reference keeps BF16 model copies so it can isolate the scale policy from the optimizer implementation.

## Matched training data

The four-layer 165.6M E128 decoder has width 768, 128 routed H128 experts per layer, top four, a shared H512 expert, BF16 attention and NVFP4 projections in the two NVFP4 runs. Each update uses 64 sequences of 512 byte targets. Each seed contributes one average over held-out evaluations at 2,600 through 3,000 updates in increments of 100. The table gives mean loss in nats per byte and accuracy. The final column gives the change in loss from fresh to delayed with both models read out in BF16.

| Optimizer | Full MXFP8 | Fresh NVFP4 | Delayed NVFP4 | BF16 loss change |
|---|---:|---:|---:|---:|
| AdamW | 0.620466 / 80.267% | 0.622223 / 80.234% | 0.621417 / 80.256% | −0.000927 |
| Muon | 0.576711 / 81.560% | 0.584143 / 81.347% | 0.584824 / 81.331% | +0.000587 |

The mean paired change in native loss was −0.000806 (seed SD 0.003194) on AdamW and +0.000681 (SD 0.000682) on Muon. Accuracy changed by +0.0217 and −0.0167 percentage points. The BF16 results point in the same directions. Three seeds leave substantial uncertainty.

At exactly 3,000 updates, compare the delayed recipe against full MXFP8 using the original paired one-sided 95% limits. The accuracy columns are percentage points.

| Optimizer | Loss upper bound | Allowed maximum | Accuracy lower bound | Allowed minimum | Pass |
|---|---:|---:|---:|---:|---|
| AdamW | +0.00748 | +0.01708 | −0.1803 | −0.4799 | Yes |
| Muon | +0.01031 | +0.00966 | −0.3368 | −0.2942 | No |

All six runs continued to the original MXFP8 time budgets. Across 23,698 updates and eight banks per update the largest step-to-step ratio was 1.02344 with AdamW and 1.02041 with Muon. The /4 limit was 2.33333. Monitoring bank maxima only checks the upper end. Tiny block underflow, newly active all-zero banks, skipped updates and checkpoint restoration need separate tests. The reference includes diagnostic reductions. Use the [full trainer comparison](../model/README.md) for timing the fused optimizer.

[Individual results](effects.csv) · [Paired changes](changes.csv) · [All readouts and limits](summary.csv)

## Reproduction

Use the [original environment, corpus and physical GPU assignments](../../method.md). The [audit](../../../../../benchmarks/report_situ_lag.py) verifies the controls, source signatures, initial model, consumed data and scale histories. The new runs reuse the existing directional and MXFP8 controls.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_lag adamw "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_lag muon "$out" &
muon=$!
wait "$adam" && wait "$muon" || exit 1
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_lag "$out"
```
