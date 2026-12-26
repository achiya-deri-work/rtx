# Does each expert matrix need its own Muon scale?

[Interactive curves](index.html) · [Experiment design](protocol.md) · [Scores](scores.csv) · [Paired changes](summary.csv) · [Measured steps](probes.csv)

**Keep independent RMS 0.2 as the quality reference for 8K.** A single scale recovered most of the validation improvement. The additional benefit from equalizing matrices was clearest for NVFP4 accuracy at 8K. At 4K the shared scale did slightly better on average. These are three seeds on one architecture over 1,000 updates. Public defaults stay unchanged.

## Held-out results

Native loss in nats per byte, averaged over updates 800, 900 and 1,000 within each seed, then over seeds 731–733. The paired change is per-matrix minus shared, with sample standard deviation over seeds. Accuracy changes use percentage points.

| Tokens | Experts | Shape | Shared | Per matrix | Paired loss change ± SD | Accuracy change |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | NVFP4 | 0.98652 | 0.97939 | 0.97992 | +0.00054 ± 0.00249 | −0.009 |
| 4,096 | MXFP8 | 0.98165 | 0.96959 | 0.97080 | +0.00121 ± 0.00455 | −0.027 |
| 8,192 | NVFP4 | 0.92085 | 0.91389 | 0.91120 | −0.00269 ± 0.00299 | +0.148 |
| 8,192 | MXFP8 | 0.91650 | 0.90282 | 0.90175 | −0.00108 ± 0.00195 | +0.007 |

Both RMS rules beat the shape rule on late loss in 12 of 12 pairs with native and common BF16 evaluation. The 12 pairs share three seeds. At 8K the shared rule recovered 72% of the mean NVFP4 improvement and 93% for MXFP8. Independent scaling beat shared on late loss in two of three seeds in each precision. The NVFP4 accuracy gain held on all three seeds. Under common BF16 evaluation, the corresponding loss differences were −0.00258 and −0.00099.

At 8K the NVFP4 loss gap to matched MXFP8 went from 0.00436 with shape scaling to 0.01106 with shared scaling and 0.00945 with independent scaling. The gain from correcting total step size was larger for MXFP8.

Step 1,000 means follow. For NVFP4 at 8K, independent scaling improved endpoint loss and accuracy over shared scaling in all three seeds. One loss win was only 0.00008.

| Tokens | Experts | Shared loss | Per-matrix loss | Shared accuracy | Per-matrix accuracy |
|---:|---|---:|---:|---:|---:|
| 4,096 | NVFP4 | 0.95563 | 0.95668 | 70.399% | 70.363% |
| 4,096 | MXFP8 | 0.94830 | 0.94910 | 70.682% | 70.603% |
| 8,192 | NVFP4 | 0.89305 | 0.89074 | 72.228% | 72.336% |
| 8,192 | MXFP8 | 0.88283 | 0.88237 | 72.557% | 72.512% |

## What the comparison isolates

The [shape rule](../README.md) multiplies the BF16 direction after five Newton–Schulz iterations by 0.2 × √512. Its measured update RMS varies with the gradient spectrum. The [per-matrix rule](../exact/README.md) divides each direction by its own RMS and multiplies by 0.2. This changes the size of the total update and how much goes to each matrix.

The new **shared rule** multiplies all expert directions by 0.2 divided by their combined RMS in FP32. This preserves the relative magnitudes of the directions while matching the total step size of the per-matrix rule. All 576 matrices have 65,536 elements each. Each of six blocks has 32 experts with separate gate, up and down matrices. Gate and up share storage, so their bank contributes twice as many entries as down. A zero direction stays zero. All three arms apply the same learning rate of 0.0003 and separate decay. All non-routed parameters use AdamW.

Each comparison holds the device, initialization, training bytes, evaluation batches, random state, per-block gradient clipping and kernel plans fixed. We reuse the previous shape and per-matrix runs. The shared runs use the same 49M D512 decoder with top-4 SiTU experts of width 128, an H512 shared branch, MXFP8 attention projections and BF16 attention. Precision labels refer to both directions of the routed experts. Compare within a token count. The two pools consume different amounts of data.

## Why a fixed LR increase is a different experiment

The table gives the target divided by the measured RMS on the original shape trajectory, seed 731. For the first step only, multiplying the original update by this factor reproduces the shared rule. Later ratios describe what it would take to normalize that specific baseline step after the trajectories have diverged.

| Tokens | Experts | Step 1 | Step 10 | Step 100 | Step 500 | Step 1,000 |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | NVFP4 | 1.90× | 2.07× | 1.19× | 1.08× | 1.10× |
| 4,096 | MXFP8 | 2.72× | 2.49× | 1.38× | 1.11× | 1.11× |
| 8,192 | NVFP4 | 2.09× | 2.20× | 1.23× | 1.09× | 1.10× |
| 8,192 | MXFP8 | 2.92× | 2.53× | 1.42× | 1.11× | 1.12× |

## Measurement checks

The grouped optimizer reproduced the independent rule on seed 731 for the first 100 updates on each card and precision. The histories, state, gradients, routes, RNG and validation values all matched. For each new run the audit checks data hashes, initial weights, first training metrics and gradient norms, finite histories, changing states, and aligned evaluation RNG. At steps 1, 10, 100, 500 and 1,000 we subtract the decayed previous master from the FP32 master after the update.

Across all 60 shared measurements, the aggregate RMS was within 1.81 × 10⁻¹¹ of 0.00006. The audit also checks the 576 individual step sizes against a single rescaling of the first shape update for each precision and pool on seed 731.

For equal-sized nonzero matrices, let rᵢ be the RMS of the measured change for matrix i. The cosine between that step and the result of normalizing each of its matrices to equal RMS is mean(rᵢ) / sqrt(mean(rᵢ²)). This follows by summing per-matrix dot products. It measures the effect of reallocating magnitudes at the same point in training. It cannot predict alignment between two independently trained models.

At 8K the mean cosine rose from 0.9857 to 0.9997 for NVFP4 and from 0.9814 to 0.9990 for MXFP8 between steps 1 and 1,000. Equalizing matrices had more room to change updates early.

This study measures learning. The shared graph holds every intermediate direction and has a cross-layer reduction dependency. Its throughput has not been qualified.

## Reproduction

Use the same two RTX 5090s, Torch 2.15 CUDA 13.2 and local TinyStories cache. Omit the output directory arguments to the report and plot commands to use the archived data.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_muon_global "$out" --tokens 4096
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_muon_global "$out" --tokens 8192
python -m benchmarks.report_situ_muon_global "$out" --verify-data
python -m benchmarks.plot_situ_muon_global "$out"
```
