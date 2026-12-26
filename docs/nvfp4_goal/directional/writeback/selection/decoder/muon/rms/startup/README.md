# Three Newton–Schulz iterations for the first routed update

[Interactive comparison](index.html) · [Protocol](protocol.md) · [Validation scores](scores.csv) · [Paired changes](summary.csv) · [Training windows](training.csv) · [Measured updates](updates.csv)

**Keep five iterations from update one.** Three iterations on the first update improved native validation loss at steps 1 and 10 in all 12 pairs. On the primary 8K NVFP4 comparison all three seeds had worse loss and accuracy over steps 800–1,000. The [predeclared requirements](protocol.md) for a longer study were missed.

## Validation results

Each entry is the trial minus five iterations throughout. Average steps 800, 900 and 1,000 within a seed for the late window and then average the three paired changes. Loss is in nats per byte. Lower is better. Accuracy changes are percentage points.

| Tokens | Routed precision | Step 1 loss | Step 10 loss | Step 100 loss | Late loss ± paired SD | Late accuracy | Step 1,000 loss |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | NVFP4 | −0.01326 | −0.00028 | −0.00166 | −0.00151 ± 0.00298 | −0.003 | −0.00100 |
| 4,096 | MXFP8 | −0.01140 | −0.00035 | −0.00052 | +0.00061 ± 0.00341 | −0.058 | +0.00030 |
| 8,192 | NVFP4 | −0.01376 | −0.00030 | −0.01300 | +0.00141 ± 0.00126 | −0.100 | +0.00200 |
| 8,192 | MXFP8 | −0.01089 | −0.00053 | +0.00766 | +0.00097 ± 0.00212 | −0.022 | −0.00124 |

At 8K, late NVFP4 loss went from 0.91120 to 0.91261. Accuracy went from 71.772% to 71.673%. The loss changes for seeds 731, 732 and 733 were +0.002535, +0.001647 and +0.000052. The third result was close to a tie. With common BF16 evaluation the mean change was +0.00134 and all three signs stayed the same. The gap to equally treated MXFP8 went from 0.00945 to 0.00989 in native evaluation.

At 4K the late NVFP4 mean improved, with two seeds better and one worse. Mean accuracy barely changed and MXFP8 loss increased. The two pools overlap in held-out data and have different training budgets, so these results cannot establish a batch-size effect.

The [training records](training.csv) show a similar early improvement. At 8K, NVFP4 training loss fell by 0.01347 on the first batch after the changed update and by 0.00233 on average over steps 101–500. Across steps 501–1,000 the mean training change was −0.00008. The early directional improvement alone gave little guidance on the eventual validation result.

## Why change only the first update?

In the [direction comparison](../alignment/README.md), the initial NVFP4 weight gradient had cosine 0.987 with a local FP32-derived reference at 8K. After five Newton–Schulz iterations the direction had cosine 0.500 with the five-iteration reference update. Using the third iterate improved that to 0.671. Five iterations were closer on all later sampled updates. This study tests whether the better initial agreement translates into better learning.

## Controls and limits

The 49.1M decoder has six D512 blocks with 32 routed H128 SiTU experts per block and four routes per token. Only routed experts use Muon and switch between NVFP4 and MXFP8 for forward and backward. AdamW updates the other parameters. Both schedules normalize every gate, up and down direction independently to RMS 0.2 before multiplying by LR 0.0003. Clipping, Nesterov momentum, decay, initialization, kernel choices and training streams are fixed within a pair.

In the trial, only the first update uses a separate three-iteration CuTe path. Update two and all later steps replay the original five-iteration CUDA graph. The measurement includes additional reference calculations during the first two updates, so this study makes no speed claim. The baseline replays use the same extra checks and early validation.

The seed controls both initialization and example ordering. Seed 731 informed the hypothesis. Seeds 732 and 733 test transfer within this cohort. Each pool uses a different RTX 5090. The 4K and 8K runs consume 4.096M and 8.192M targets respectively. Each validation covers 16 held-out batches with the same batch size as training. The two validation pools overlap. The three seeds are paired within each pool.

All 12 baseline replays matched the first 100 archived updates and checkpoint hashes, including gradients, routing and RNG. The trial used the same initial matrices, first gradients and first momentum. The FP32 masters after updates one and two exactly matched a reference using the corresponding intermediate from the full five-step solver. All 27,648 decay-adjusted matrix updates across both schedules were within 1.3 × 10⁻¹⁰ of RMS 0.00006.

## Reproduction

Use the [exact RMS environment](../exact/README.md) and the original devices. The two training commands can run concurrently. The reports can also read the compressed recordings by omitting the directory argument.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.train_situ_muon_startup "$out" --tokens 4096
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.train_situ_muon_startup "$out" --tokens 8192
python -P -m benchmarks.report_situ_muon_startup "$out" --verify-data
python -P -m benchmarks.plot_situ_muon_startup "$out"
```
