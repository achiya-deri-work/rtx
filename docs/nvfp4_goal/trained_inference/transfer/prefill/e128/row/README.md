# Do finer NVFP4 weight scales improve trained expert inference?

**Keep the trained 16×16 scales for H128 snapshots.** Taking the lower-error scale for every 16 weights cut squared weight error by 39–41% on E128. The loss change was small. On six E32 checkpoints this improved mean loss for both optimizers but accuracy fell in five of six cases. No policy improved both mean metrics across both models and optimizers.

[E128 protocol](protocol.md) · [Per-pool intervals](quality.csv) · [Weight error](weights.csv) · [E32 transfer protocol](transfer.md) · [Per-seed results](transfer.csv)

## Held-out effects of the lower-error grid

Changes are relative to the original frozen NVFP4 snapshot at the same checkpoint. Lower loss and higher accuracy are preferable. Each E128 row averages five pool sizes on one checkpoint. Each E32 row averages three seeds at 8,192 tokens. Accuracy changes are percentage points.

| Model | Optimizer | Loss change | Accuracy change | Cases with lower loss | Cases with higher accuracy |
|---|---|---:|---:|---:|---:|
| E128 | AdamW | −0.000159 | +0.01358 | 5/5 | 4/5 |
| E128 | Muon | −0.000220 | +0.00618 | 4/5 | 2/5 |
| E32 | AdamW | −0.000108 | −0.02874 | 2/3 | 0/3 |
| E32 | Muon | −0.000356 | −0.00229 | 2/3 | 1/3 |

The [E128 checkpoints](../README.md) use 1,024 validation windows at each size, with changed routing pools. We resampled complete pools in 10,000 paired draws. Only the Muon 512-token loss interval excluded zero for the primary candidate, at −0.000404 [−0.000780, −0.000050]. All ten accuracy intervals include zero. The same validation windows appear at several sizes. These results have limited power to estimate small changes across training runs.

For [E32](../../../README.md), the first layer retained all expert assignments. By the final layer, membership overlap with original NVFP4 averaged 94.8% on AdamW and 92.0% on Muon. We changed only static weight packs. Upstream perturbations can affect routing in later layers, so a reduction in local reconstruction error does not guarantee better task metrics.

## What changed

Training uses a single scale per 16×16 tile to support both matrix orientations. The frozen forward layout already repeats it across 16 rows. We can store independent row scales in exactly the same space. Both recipes use the original outer factors, E4M3 block scales and an E2M1 grid chosen between amax/4 and amax/6.

The primary candidate compares decoded squared error to the BF16 weights for each 1×16 group. It copies the eight bytes of packed weights and their scale from the row pack only when the error falls. Ties keep the square bytes. On E128 the resulting snapshots use row scales for 80–82% of groups. Relative weight L2 error fell from 11.07–11.19% to 8.62–8.63%. The final E128 snapshot still occupies 89.92 MiB. The experimental packer temporarily keeps several alternatives for the comparison.

| Alternative | E128 AdamW Δloss | E128 Muon Δloss | E32 AdamW Δloss | E32 Muon Δloss |
|---|---:|---:|---:|---:|
| Row for both products | −0.000256 | −0.000174 | −0.000027 | −0.000110 |
| Row for gate/up only | −0.000217 | −0.000054 | +0.000026 | −0.000122 |
| Row for down only | −0.000076 | +0.000098 | +0.000096 | +0.000086 |
| Require over 50% error reduction | −0.000118 | −0.000173 | +0.000102 | −0.000024 |

Changing down alone raised E128 AdamW loss at 4K and lowered E128 Muon accuracy at 8K, with both paired intervals excluding zero. Keep these comparisons exploratory given the number of choices screened.

## Controls and reproduction

E128 used the same captured fullgraph for every pack at a given shape. We checked changed-input replay against the compiled callable, reproduced control logits and metrics, then restored and rescored the original bytes. The E32 transfer used eager inference, comparing all sixteen validation batches and expert membership against the original training readout. A first attempt triggered a new shared expert search on copied journals. We discarded it and pinned the archived [shared and routed plans](../../banks/README.md) on new copies. The accepted runs added no tuning trials. This is a quality study. No timing or training speedup is claimed.

The [kernel checks](../../../../../../../tests/test_frozen_situ_grids.py) independently index scale bytes, verify gate/up interleaving and compare the two native encoders to an E2M1 rounding oracle on SM120. The oracle multiplies by the rounded FP32 reciprocal to match native rounding at midpoints.

Use the original [E128 checkpoints](../protocol.md), [short prefill journals](../short/README.md) and [E32 checkpoints and caches](../../../README.md). Set `e128`, `short` and `transfer` to those three directories respectively.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    opt=adamw
    if ((i)); then opt=muon; fi
    cp -r "$short/cache$i" "$transfer/transfer-cache$i" "$out/"
    python -m benchmarks.prefill_e128_row "$opt" "$e128/$opt.pt" "$out/cache$i" "$out/scores$i.json"
    python -m benchmarks.prefill_e32_row "$transfer" "$out" "$i"
done
python -m benchmarks.report_e128_row "$out"
python -m benchmarks.report_e32_row "$out"
```

For offline verification pass this directory to both report commands. Compressed raw scores include [E128 AdamW](scores0.json.gz), [E128 Muon](scores1.json.gz), E32 AdamW [711](row-adamw-711.json.gz), [712](row-adamw-712.json.gz), [713](row-adamw-713.json.gz) and E32 Muon [711](row-muon-711.json.gz), [712](row-muon-712.json.gz), [713](row-muon-713.json.gz).
