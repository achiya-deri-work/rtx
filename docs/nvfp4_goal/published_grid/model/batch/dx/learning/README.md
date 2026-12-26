# 32K H128 training quality

[Interactive comparison](index.html) · [Frozen protocol](protocol.md) · [Interleaved speed qualification](../README.md)

This study compares genuine MXFP8 and NVFP4 training at 32,768 next-byte targets per update. Each paired run controls initialization, input order, optimizer settings, routing policy, token budget and hardware. The 124M model uses E64 top-8, the 166M model E128 top-4. Both use H128 experts. Both have Muon and AdamW cohorts with seeds 711, 712 and 713.

**All 24 runs completed and passed the data audit.** At equal measured GPU time NVFP4 improved native loss and accuracy together on all 60 late comparisons across 12 pairs. At equal targets it had higher mean loss in all four cohorts. Each seed supplied five correlated readouts on the same validation set. The fixed-token endpoint test passed for both AdamW cohorts and E128 Muon. E64 Muon missed the loss bound narrowly.

| Model | Optimizer | Mean peak allocation MX → NV, MiB | Δ loss at 3,000 steps | Δ loss at matched time | Δ accuracy at matched time |
|---|---|---:|---:|---:|---:|
| E64 | Muon | 4,054 → 3,545 | +0.00742 | −0.01318 | +0.386 pp |
| E64 | AdamW | 4,615 → 4,105 | +0.00320 | −0.02261 | +0.667 pp |
| E128 | Muon | 4,478 → 4,100 | +0.00780 | −0.00977 | +0.292 pp |
| E128 | AdamW | 5,166 → 4,792 | +0.00292 | −0.02214 | +0.612 pp |

All deltas are NVFP4 minus MXFP8. Time columns use the last budget of each pair. Peak training allocations include the validation model and resident input stream. The dashboard reads the local snapshot. Compare paired ratios since the two model sizes ran on different devices.

## Decoder architecture

Both models have four causal decoder blocks. Each block applies RMSNorm before attention and before the MoE, with residual additions after each branch. Attention uses D64 multi-head attention, QK RMSNorm, FP32 RoPE tables with base 10,000, and no dropout. The attention core is BF16 SDPA. Both learned projection pairs and both SiTU branches use the training format. A final RMSNorm feeds the tied BF16 output head. The head has 257 classes with 15 temporary zero rows for GEMM alignment. See the [decoder constructor](../../../../../../../benchmarks/compare_situ_published_model.py) and [MoE setup](../../../../../../../benchmarks/eden_sparse.py).

| Per block unless indicated | E64 | E128 |
|---|---:|---:|
| Model width | 1,024 | 768 |
| Attention heads | 16 | 12 |
| Routed SiTU experts | 64 × H128 | 128 × H128 |
| Active routed experts per token | 8 | 4 |
| Always-on shared SiTU expert | H512 | H512 |
| Active gated channels per token | 1,536 | 1,024 |
| Assignments per expert at 64 × 512 tokens | 4,096 | 1,024 |
| Routed parameters across the model | 100,663,296 | 150,994,944 |
| Total parameters | 124,283,400 | 165,584,904 |
| Active parameters per token | 36,203,016 | 19,308,552 |

Each SiTU-GLU expert has two input projections and one down projection. Active counts subtract the unselected expert matrices in all four layers and count the tied embedding once. E128 activates 11.66% of its parameters per token. Its router projects to 64 dimensions, then runs five Sinkhorn iterations and exact balancing over all 32,768 tokens. Causal masking applies within each 512-token sequence. Routing couples the sequences in the batch, which limits conclusions about incremental decoding. Every expert gets work on every update, so optimizer and weight preparation costs still cover the full bank.

## E64 with Muon at 32K

All three seeds finished. At equal GPU time NVFP4 improved both loss and accuracy on all 15 late comparisons. At fixed targets MXFP8 led on both metrics throughout that window.

| Comparison | MXFP8 loss | NVFP4 loss | MXFP8 accuracy | NVFP4 accuracy |
|---|---:|---:|---:|---:|
| 3,000 updates each | 0.57320 | 0.58061 | 81.643% | 81.437% |
| GPU time of 3,000 MXFP8 updates | 0.57320 | 0.56002 | 81.643% | 82.029% |
| Five late checkpoints at equal tokens | 0.57888 | 0.58597 | 81.491% | 81.276% |
| Five late checkpoints at equal GPU time | 0.57888 | 0.56463 | 81.491% | 81.917% |

The preset joint endpoint test **missed**. The one-sided upper bound on NVFP4 excess loss was 0.00897145 against a margin of 0.00896821. Accuracy passed with a lower bound of −0.28345 percentage points against −0.28832 allowed. Rounding the bounds to four decimals hides the loss miss. The common BF16 evaluation reduced the endpoint loss difference from +0.00742 to +0.00491. These estimates use only three seeds.

## E128 with Muon at 32K

All three paired seeds completed. The [paired observations](points.csv) favor NVFP4 for loss and accuracy at each of 15 late matched-time observations. MXFP8 leads at each of the 15 corresponding equal-token observations. These are repeated measurements of three pairs, with a single validation set.

| Comparison | MXFP8 loss | NVFP4 loss | MXFP8 accuracy | NVFP4 accuracy |
|---|---:|---:|---:|---:|
| 3,000 updates each | 0.57169 | 0.57949 | 81.706% | 81.496% |
| GPU time of 3,000 MXFP8 updates | 0.57169 | 0.56193 | 81.706% | 81.998% |
| Five late checkpoints at equal tokens | 0.57727 | 0.58543 | 81.547% | 81.309% |
| Five late checkpoints at equal GPU time | 0.57727 | 0.56695 | 81.547% | 81.852% |

The [endpoint test](summary.csv) narrowly passed. At equal tokens the one-sided 95% upper bound on extra loss was 0.00898 against a 0.00948 margin. The accuracy lower bound was −0.244 percentage points against −0.285 allowed. The margins come from just three MXFP8 controls. The average fixed-token disadvantage is real in this sample. A common BF16 evaluation reduced the endpoint loss gap from 0.00780 to 0.00525. Rounding during evaluation explains only part of the gap.

## Time to the MXFP8 endpoint with Muon

The [supplementary calculation](crossings.csv) follows the earlier [dense comparison](../../../../../tail/precision/batch/speed/thorough/update/learning/README.md). It uses the first observed NVFP4 checkpoint matching or improving both native validation metrics of that seed’s final MXFP8 model and retaining both through the remaining observations. No interpolation. The previous miss and the number of subsequent matching observations show how much the sampling interval limits the estimate. This descriptive calculation is separate from the preset quality test.

| Model | Seed | MXFP8 time at step 3,000 | Previous NVFP4 miss | First sustained match | NVFP4 time | Time saved | Matching samples including first |
|---|---:|---:|---:|---:|---:|---:|---:|
| E64 | 711 | 171.13 s | 3,000 | 3,374 | 147.36 s | 13.89% | 5 |
| E64 | 712 | 171.22 s | 3,000 | 3,365 | 147.39 s | 13.92% | 5 |
| E64 | 713 | 171.73 s | 3,380 | 3,510 | 153.93 s | 10.36% | 4 |
| E128 | 711 | 123.55 s | 3,000 | 3,166 | 106.43 s | 13.86% | 5 |
| E128 | 712 | 123.59 s | 3,315 | 3,438 | 115.07 s | 6.89% | 3 |
| E128 | 713 | 123.55 s | 3,189 | 3,312 | 110.76 s | 10.35% | 4 |

## E64 with AdamW at 32K

At equal GPU time NVFP4 led on both native metrics in all 15 late observations. At equal tokens MXFP8 led on both in 13. The other two observations split between one NVFP4 win on both and one mixed outcome. NVFP4 first matched both endpoint metrics at steps 3,449, 3,454 and 3,455 and retained them for all subsequent observations. That saved 13.82–13.86% of measured training time.

| Comparison | MXFP8 loss | NVFP4 loss | MXFP8 accuracy | NVFP4 accuracy |
|---|---:|---:|---:|---:|
| 3,000 updates each | 0.61528 | 0.61848 | 80.432% | 80.361% |
| GPU time of 3,000 MXFP8 updates | 0.61528 | 0.59267 | 80.432% | 81.099% |
| Five late checkpoints at equal tokens | 0.62063 | 0.62417 | 80.278% | 80.165% |
| Five late checkpoints at equal GPU time | 0.62063 | 0.59866 | 80.278% | 80.907% |

The preset endpoint test passed. The one-sided loss bound was +0.00740 against a +0.01949 margin and the accuracy bound was −0.199 percentage points against −0.530 allowed. Common BF16 evaluation reduced the mean endpoint loss difference from +0.00320 to +0.00133.

## E128 with AdamW at 32K

All three pairs completed. MXFP8 led on native loss and accuracy at every one of the 15 late equal-token observations. NVFP4 led on both at all 15 equal-time observations. At the first extra validation after 3,000 steps it already matched both MXFP8 endpoint metrics on each seed and retained the lead. These checks were at steps 3,277, 3,272 and 3,281, saving 13.78–13.82% of measured training time. The [sampling intervals](crossings.csv) leave the exact crossing time unknown.

| Comparison | MXFP8 loss | NVFP4 loss | MXFP8 accuracy | NVFP4 accuracy |
|---|---:|---:|---:|---:|
| 3,000 updates each | 0.61493 | 0.61784 | 80.457% | 80.360% |
| GPU time of 3,000 MXFP8 updates | 0.61493 | 0.59279 | 80.457% | 81.069% |
| Five late checkpoints at equal tokens | 0.62056 | 0.62439 | 80.273% | 80.173% |
| Five late checkpoints at equal GPU time | 0.62056 | 0.60058 | 80.273% | 80.852% |

The preset endpoint test passed. The one-sided loss bound was +0.00417 against a +0.01692 margin. The accuracy bound was −0.121 percentage points against −0.466 allowed. The wide margins reflect variation among the three AdamW controls. Common BF16 validation reduced the mean endpoint loss difference from +0.00292 to +0.00094. Despite the smaller precision gap, **Muon achieved lower absolute loss than AdamW in both formats** at 3,000 steps under these hyperparameters.

## Sustained throughput

The [per-seed timing report](sustained.csv) splits steps 101–3,000 into 29 consecutive windows per run. Each observation is the GPU time per update averaged over 100 steps. The percentiles describe those averages. Each ratio compares the same step interval and data in sequential precision runs. This check describes how steady the speedup was during learning. Use the [interleaved test](../README.md) for qualification.

| Model | Optimizer | Full timed run, range over seeds | Windows at or above 1.30× | Slowest and fastest window |
|---|---|---:|---:|---:|
| E64 | Muon | 1.309–1.314× | 85/87 | 1.294–1.324× |
| E64 | AdamW | 1.342–1.343× | 87/87 | 1.334–1.349× |
| E128 | Muon | 1.227–1.236× | 0/87 | 1.209–1.243× |
| E128 | AdamW | 1.270–1.273× | 0/87 | 1.258–1.277× |

## Reading the evidence

* **Fixed data** compares 3,000 optimizer steps and 98,304,000 target bytes per arm. The endpoint quality test uses control margins frozen before NVFP4. Also examine the last five observations to see whether the endpoint is representative.
* **Fixed GPU time** evaluates NVFP4 at the time taken by MXFP8 to reach five reference checkpoints. More targets can fit in a faster arm. The first 100 updates, startup and validation are excluded.
* **Native validation** uses each training format. **Common BF16 validation** reruns the trained decoder in BF16, recomputing the route from that model's activations. It helps distinguish learned weight changes from evaluation rounding.
* Each seed pairs two precisions with the same initial weights and sequence order. Seed 711 also reproduces the original 524 Muon training readings. The other seeds shuffle examples within the fixed and extra windows separately. There is one held-out set, so this remains a single-corpus experiment.
* Timing is sequential. Keep it separate from the four-group throughput qualification. Peak allocation includes resident training data and a common evaluation model. The setup peak measured during compilation is a different quantity.

During the run, `live.csv` and `readings.csv` come directly from the two logs. The report writes `progress.csv` for validated arms, `runtime.csv` and `points.csv` for pairs, and `summary.csv` and `sensitivity.csv` for complete cohorts. The native data endpoint row in the summary contains the quality bounds. Empty tables are omitted.

## Reproduction

Use the same device UUIDs, PyTorch stack and TinyStories shard as the [32K comparison](../README.md). Run from the repo root with separate empty output directories when starting a new experiment. The trainer can reuse a completed arm in its output directory after checking its protocol, model reference, seed and data. An interrupted arm restarts from initialization.

```bash
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_h128_pool 128 --out "$out"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_h128_pool 64 --out "$out"
```

To audit the archived results directly, use the command below. Add `--partial` for a partial archive. The live snapshot generator already performs the data checks before including an arm. The final offline rebuild replaces live status with the completed comparisons.

```bash
python -m benchmarks.report_situ_h128_pool --verify-data
python -m pytest -q tests/test_situ_h128_pool.py tests/test_situ_h128_learning.py
```
