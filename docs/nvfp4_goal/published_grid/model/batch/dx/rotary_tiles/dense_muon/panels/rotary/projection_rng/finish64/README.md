# E128 training with an MXFP8 finish or MXFP8 evaluation alone

[Interactive results](index.html) · [Protocol](protocol.md) · [All 60 comparisons](points.csv) · [Paired seed effects](seeds.csv) · [Bounds](summary.csv) · [Speed and memory](performance.csv)

**Keep the NVFP4 training loop. For this model, evaluate the same weights in MXFP8 when that is the intended deployment precision.** This improved both held-out loss and accuracy in all 30 fixed-data comparisons. It also passed the existing endpoint limits for both optimizers. Fully NVFP4 training and evaluation still missed both Muon limits. Full MXFP8 training scored best in all 30 fixed-data comparisons and took longer.

Using MXFP8 for the final 64 updates gave little benefit beyond the change in evaluation. The latter accounted for 95.5% of the mean Muon loss reduction at matched data. With AdamW the extra training change hurt both metrics on average. Training speed remained above 1.30× on all six runs in either case. These are measured warm update times against the archived MXFP8 runs. [Validation overhead](live/README.md) is separate.

## Matched data

Mean held-out results over the five stopping points from 2,600 through 3,000 updates, averaged over three seeds per optimizer.

| Optimizer | Training | Evaluation | Loss | Accuracy | Training speed vs MXFP8 |
|---|---|---|---:|---:|---:|
| Muon | NVFP4 | NVFP4 | 0.584976 | 81.322% | 1.315× |
| Muon | NVFP4 | MXFP8 | 0.582148 | 81.413% | 1.315× |
| Muon | NVFP4 then 64 MXFP8 | MXFP8 | 0.582014 | 81.416% | 1.305× |
| Muon | MXFP8 | MXFP8 | 0.576711 | 81.560% | 1.000× |
| AdamW | NVFP4 | NVFP4 | 0.625566 | 80.117% | 1.347× |
| AdamW | NVFP4 | MXFP8 | 0.623620 | 80.180% | 1.347× |
| AdamW | NVFP4 then 64 MXFP8 | MXFP8 | 0.623702 | 80.166% | 1.337× |
| AdamW | MXFP8 | MXFP8 | 0.620466 | 80.267% | 1.000× |

For Muon the change in evaluation lowered mean loss by 0.002828 and raised accuracy by 0.0911 percentage points. With MXFP8 evaluation fixed, changing the final 64 updates moved loss by +0.000132, −0.000263 and −0.000272 on the three seeds. Common BF16 evaluation gave a mean change of −0.000188. The training change met the direction checks on mean loss, with seed-dependent effects.

For AdamW the change in evaluation lowered loss by 0.001946 and raised accuracy by 0.0625 percentage points. The extra training changes were +0.000148, +0.000147 and −0.000048. The mean BF16 loss change was +0.000059. All three seeds lost accuracy from switching training compared with switching evaluation alone.

### Endpoint test at 3,000 updates

The limits come from the sample standard deviations of the three full MXFP8 controls. The table uses the original paired, one-sided 95% bounds with two degrees of freedom. Both limits must pass. With only three seeds and multiple experiments on the same controls, passing this screen supports a follow-up on independent orders. It does not establish identical learning or transfer to another model.

| Optimizer | Recipe | Loss upper bound / maximum | Accuracy lower bound / minimum (pp) | Decision |
|---|---|---:|---:|---|
| Muon | All NVFP4 | +0.01112 / +0.00966 | −0.36663 / −0.29422 | Miss |
| Muon | MXFP8 evaluation | +0.00792 / +0.00966 | −0.26036 / −0.29422 | Pass |
| Muon | MXFP8 finish | +0.00871 / +0.00966 | −0.28989 / −0.29422 | Pass |
| AdamW | All NVFP4 | +0.00701 / +0.01708 | −0.21070 / −0.47989 | Pass |
| AdamW | MXFP8 evaluation | +0.00434 / +0.01708 | −0.11754 / −0.47989 | Pass |
| AdamW | MXFP8 finish | +0.00485 / +0.01708 | −0.13369 / −0.47989 | Pass |

## Matched GPU time

| Optimizer | NVFP4 loss / accuracy | MXFP8 evaluation | MXFP8 finish | Full MXFP8 |
|---|---:|---:|---:|---:|
| Muon | 0.562382 / 82.006% | 0.559629 / 82.101% | 0.559281 / 82.085% | 0.576711 / 81.560% |
| AdamW | 0.597157 / 80.957% | 0.595316 / 81.013% | 0.595759 / 80.996% | 0.620466 / 80.267% |

The maximum time-budget error was 0.017%. MXFP8 evaluation on NVFP4-trained weights beat full MXFP8 training in loss and accuracy at every measured time budget. The same held for the MXFP8 finish. The uninterrupted run fit 20–21 additional Muon or 22–23 additional AdamW updates. Against the evaluation-only choice, switching training reduced Muon loss by 0.000348 at matched time and by 0.000152 at the exact same update count. It lost 0.0157 accuracy points at matched time. AdamW lost on both metrics.

## Cost of the switch

The finish added 0.71% to Muon and 0.78% to AdamW GPU training time through step 3,000. It reached 1.303–1.309× MXFP8 with Muon and 1.335–1.338× with AdamW. The copied state was 1,581 MiB for Muon and 2,211 MiB for AdamW. Its copy took 2.32 and 3.18 ms respectively, once per finish. The rest of the roughly 0.61 s cost came from slower updates. The secondary graph took 8–18 seconds to prepare and warm. Benchmarks with both graphs, the BF16 evaluation model and GPU-resident data peaked at 6,497 MiB and 7,879 MiB of allocated memory during training intervals.

All 23,729 overlapping NVFP4 loss, accuracy and gradient norm triplets matched the original histories. The six runs completed 60 separate finishes, or 3,840 MXFP8 updates, without nonfinite values. Over steps 101–3,000 the mean clipping fraction stayed at 12.97% for Muon and 0.034% for AdamW.

## What the comparison measures

The 165.6M-parameter E128 decoder has four D768 blocks. Each block uses RMS prenorm, QK normalization, FP32 RoPE, BF16 causal attention with twelve 64-wide heads, four of 128 H128 routed SiTU experts per token and one H512 shared branch. The whole batch participates in balanced routing. The BF16 latent router projection with FP32 expert scores is fixed across training arms. The common BF16 evaluation uses FP32 router arithmetic. Changes to earlier layers can change expert assignments.

We repeated seeds 711–713 with each optimizer on its original HOME RTX 5090. GPU 1 ran Muon with AdamW on remaining parameters. GPU 0 ran AdamW. Seed 711 uses the original TinyStories byte order, and seeds 712 and 713 also shuffle windows. The training batch has 64 windows of 512 targets. Step 3,000 covers 98,304,000 targets. All validations use the same 524,288 disjoint targets. Steps, windows and evaluations from one seed are correlated.

- **NVFP4** uses the [inline training recipe](../README.md), with 4/6 forward and stochastic MS-EDEN backward for QKV, O, shared SiTU and routed SiTU. This run continued uninterrupted through all budgets.
- **MXFP8 evaluation** uses those exact same trained weights. For scoring, it switches all four product families to the MXFP8 training implementation. It leaves the optimizer untouched.
- **MXFP8 finish** switches those products in both directions for the final 64 updates. The new graph receives all model weights, FP32 masters, momentum, AdamW moments, counters and RNG. Only the NVFP4-specific scaling summaries have no counterpart. Each copy must exactly match before the new graph advances. The learning rate stays fixed.
- **Full MXFP8** uses the [archived same-seed measurements](../../neighbors/README.md). The training precision stays MXFP8 throughout. The comparison checks hashes of the data windows, validation, initialization and the source records. Both freshly compiled training graphs must reproduce the original warmup histories.

Each late point is a separate training endpoint. For the step-3,000 comparison, the two continuations start from the same state after 2,936 updates and read the same final 64 batches. The runs at steps 2,600 through 2,900 each take their own branch. No model receives multiple switches. The primary metric averages these five losses per seed, then averages across seeds. Loss is in nats per byte. Accuracy differences are percentage points.

For equal time we measured five new branches per seed against the five [original MXFP8 GPU budgets](../../neighbors/performance.csv). The uninterrupted control advances through the same batches as the switched run, then spends the remaining time on extra updates. The [point table](points.csv) includes both scores. The `same` columns evaluate the control in MXFP8 immediately after the same number of updates as the finish. The `readout` columns score it in MXFP8 after spending the whole budget. The difference distinguishes the effect of switching from the effect of seeing additional data.

Training time covers GPU work after step 100, including input copies, metrics, backward, clipping and optimizer work. The finish adds the measured device copy between the two resident training graphs. Validation, setup, printing and correctness checks are outside the GPU intervals. Full MXFP8 timings come from separate runs. Small speed differences require interleaved confirmation. The [live evaluation check](live/README.md) measures validation and host overhead separately.

## Records and reproduction

| Optimizer | Original order | Shuffled | Shuffled |
|---|---|---|---|
| Muon + AdamW | [711](muon/finish711.json) | [712](muon/finish712.json) | [713](muon/finish713.json) |
| AdamW | [711](adamw/finish711.json) | [712](adamw/finish712.json) | [713](adamw/finish713.json) |

Use the [original environment](../../neighbors/protocol.md), Torch 2.15.0+cu132 and CuTe DSL 4.9. Start each GPU in its own shell, with i=0 for AdamW and i=1 for Muon. Set OUT to a fresh directory shared by the two jobs. The audit also needs the original training corpus to recompute the order hashes.

```bash
export CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
opt=adamw
if [ "$i" = 1 ]; then opt=muon; fi
python -m benchmarks.train_situ_finish "$opt" --out "$OUT"
# After both workers complete
python -m benchmarks.report_situ_finish --out "$OUT"
```
