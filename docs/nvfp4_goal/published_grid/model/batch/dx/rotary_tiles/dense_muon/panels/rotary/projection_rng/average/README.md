# Eight-snapshot weight averaging on E128

[Interactive comparison](index.html) · [Study plan](protocol.md) · [Individual scores](points.csv) · [Seed effects](seeds.csv) · [Group means](summary.csv) · [Endpoint limits](endpoints.csv)

**Averaging improved all 60 checkpoints in both loss and accuracy. Both precisions benefited.** The native NVFP4 loss gap widened slightly on all three Muon seeds. For AdamW the change was small and varied in sign. Keep averaging available for final scoring and compare equally averaged controls when evaluating precision.

## Equal data

Each entry averages the five stops from 2,600 to 3,000 within seed and then the three seeds. Loss is in nats per byte. Accuracy is next-byte prediction. The evaluation format in this table matches the training format.

| Optimizer | Precision | Original loss | Averaged loss | Original accuracy | Averaged accuracy |
|---|---|---:|---:|---:|---:|
| Muon | MXFP8 | 0.57671 | 0.56395 | 81.560% | 81.955% |
| Muon | NVFP4 | 0.58498 | 0.57271 | 81.322% | 81.703% |
| AdamW | MXFP8 | 0.62047 | 0.60085 | 80.267% | 80.870% |
| AdamW | NVFP4 | 0.62557 | 0.60601 | 80.117% | 80.712% |

For Muon the mean loss gap went from 0.00827 to 0.00876. The pilot change was +0.00057 and the repeat mean was +0.00045. For AdamW it went from 0.00510 to 0.00516. The pilot change was −0.00016 and the repeat mean was +0.00017. Under common BF16 evaluation, the loss gap grew from 0.00554 to 0.00655 with Muon and from 0.00319 to 0.00387 with AdamW. All 60 checkpoints also improved individually on both metrics under common BF16 evaluation.

The [step-3,000 test](endpoints.csv) compares equally averaged endpoints using the original frozen one-sided 95% limits. Muon still missed both limits. Its loss upper bound was +0.01047 against +0.00966 and its accuracy lower bound was −0.324 percentage points against −0.294. AdamW passed both, as it did without averaging. This is a three-seed comparison on an existing validation set. The repeats use two additional data orders from the same study.

## How much comes from evaluation precision?

The [extra readouts](transfer.csv) use only seeds 712 and 713. Switching the evaluation of NVFP4 weights to MXFP8 recovered a smaller part of the difference after averaging. The rest is the difference between two sets of trained weights evaluated with the same MXFP8 computation.

| Optimizer | Weights | Native loss gap | Recovered by MXFP8 evaluation | Remaining loss gap |
|---|---|---:|---:|---:|
| Muon | Original | 0.00768 | 0.00283 | 0.00485 |
| Muon | Averaged | 0.00814 | 0.00230 | 0.00584 |
| AdamW | Original | 0.00573 | 0.00195 | 0.00377 |
| AdamW | Averaged | 0.00590 | 0.00137 | 0.00453 |

These measurements isolate an evaluation change on fixed weights. The remaining difference combines all training effects, including routing changes. It cannot be assigned to forward or backward alone.

## Practical cost and stopping points

At the [first sampled stop meeting both metrics](stops.csv), each averaged model already matched or exceeded its own unaveraged step-3,000 loss and accuracy. Both Muon precisions did so at 2,600 on seed 711 and 2,700 on seeds 712 and 713. Both AdamW precisions did so at 2,600 on all three seeds. This exploratory comparison used 10.3–13.8% less measured warm GPU time, counting collection and publication for that stop. We first tested at 2,600. This is a retrospective comparison to each run's own endpoint. It does not establish an early stopping rule, speed up a training step, or measure time to a common quality across formats.

The accumulator added 631.66 MiB while averaging. [GPU event times](costs.csv) averaged 13.9 ms for NVFP4 Muon and 14.6 ms for NVFP4 AdamW per eight-snapshot window, including installing the mean and rebuilding the bank maxima. MXFP8 averaged 11.7–11.9 ms. Training costs start after step 100 and exclude setup, scoring, the diagnostic backup, restore, state checks and logging. Setup here covers training graph construction after common BF16 evaluation initialization. The reported training peak excludes scoring and temporary restoration buffers. For full wall times with scoring, see the separate [paired training benchmark](../finish64/live/paired/shared_dx/README.md).

## How the comparison works

The four-block D768 causal decoder has 165,584,904 parameters, a tied byte embedding, 12 heads of width 64, RMS prenorms, QK normalization and FP32 RoPE. Each block has an H512 shared SiTU branch and 128 routed H128 experts with top four per token. We changed QKV, O and both SiTU branches together in forward and backward. Both arms used BF16 attention, identical data and initialization per seed, and the original routing and optimizer settings. The Muon arm uses AdamW for the remaining parameters. Muon ran on GPU 1 and AdamW on GPU 0, both HOME RTX 5090s.

Each checkpoint is an independent stopping point. For example, the step-3,000 average uses the FP32 optimizer master weights at step 2,944, then every eight steps through 3,000. We cast once to each parameter's live dtype and recompute the NVFP4 expert maxima. We restore the original values before resuming the CUDA Graph. We never average optimizer moments or train from the averaged parameters. The controls use the [inline stochastic rounding schedule](../README.md). The benchmark-only shared-gradient fusion is disabled.

Each run covers 98,304,000 training targets and scores 524,288 held-out targets per evaluation. The same 36,000 recorded training loss, accuracy and gradient norm triplets matched the archives, as did the original native and BF16 scores at the five stopping points. These replays reuse prior seeds and data. The averaged readouts are new observations. The five points within a seed are correlated. The [pilot plan](protocol.md) kept seed 711 separate from seeds 712 and 713, which also include the [additional MXFP8 evaluation](transfer.md).

## Reproduce

Use the original HOME environment and corpus from the [training study](../README.md), starting at the repository root. Choose a fresh output directory. To verify just the archived measurements and rebuild the tables, run the report with its default directory.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_average adamw 711 --out "$out"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_average muon 711 --out "$out"
python -m benchmarks.report_situ_average "$out" --pilot
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.transfer_situ_average adamw 712 713 --out "$out"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.transfer_situ_average muon 712 713 --out "$out"
python -m benchmarks.report_situ_average "$out"
```

