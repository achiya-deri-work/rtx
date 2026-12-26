# Expert update directions during training

[Layer and projection means](summary.csv) · [Study design](protocol.md) · [Update magnitude](../README.md) · [Relative learning rates](../relative/README.md)

**The largest measured change in direction is on the first optimizer step.** At 8K, NVFP4 starts at 0.987 cosine with the reference weight gradient. After five Newton–Schulz iterations the direction has cosine 0.500 with the reference update. All three projections show the effect. The earlier [spectral measurements](../README.md) found that the polynomial gives substantial weight to small singular directions near initialization.

## Local agreement

The reference starts from the FP32 SiTU weight gradient rounded once to BF16. The optimizer then uses the same arithmetic as the measured paths. The table compares each path with the reference at the same stage, averaged across all 576 matrices of seed 731.

| Tokens | Training step | NVFP4 gradient | NVFP4 lookahead | NVFP4 after five iterations | MXFP8 gradient | MXFP8 after five iterations |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1 | 0.9870 | 0.9870 | 0.4437 | 0.9990 | 0.7792 |
| 4,096 | 10 | 0.9821 | 1.0000 | 0.9642 | 0.9985 | 0.9825 |
| 4,096 | 100 | 0.9909 | 0.9976 | 0.8993 | 0.9994 | 0.9907 |
| 4,096 | 500 | 0.9894 | 0.9957 | 0.9477 | 0.9993 | 0.9968 |
| 4,096 | 1,000 | 0.9875 | 0.9955 | 0.9603 | 0.9992 | 0.9975 |
| 8,192 | 1 | 0.9874 | 0.9874 | 0.5003 | 0.9990 | 0.7896 |
| 8,192 | 10 | 0.9833 | 1.0000 | 0.9599 | 0.9986 | 0.9792 |
| 8,192 | 100 | 0.9932 | 0.9981 | 0.9136 | 0.9995 | 0.9916 |
| 8,192 | 500 | 0.9913 | 0.9959 | 0.9548 | 0.9994 | 0.9972 |
| 8,192 | 1,000 | 0.9881 | 0.9951 | 0.9617 | 0.9992 | 0.9975 |

At 8K the first NVFP4 update had cosine 0.503 for gate, 0.505 for up and 0.494 for down. At update 1,000 those figures were 0.964, 0.964 and 0.957. The first-step discrepancy extends across the bank. The [learning-rate experiment](../relative/README.md) also found that suppressing down alone hurt learning.

### Would fewer iterations help?

The following scores keep the reference at five iterations. This isolates the effect of stopping the NVFP4-driven iteration early while targeting the same reference.

| Tokens | Training step | Three iterations | Four iterations | Five iterations |
|---:|---:|---:|---:|---:|
| 4,096 | 1 | **0.6534** | 0.5903 | 0.4437 |
| 4,096 | 10 | 0.6799 | 0.8303 | **0.9642** |
| 4,096 | 1,000 | 0.8522 | 0.8964 | **0.9603** |
| 8,192 | 1 | **0.6706** | 0.6435 | 0.5003 |
| 8,192 | 10 | 0.6936 | 0.8324 | **0.9599** |
| 8,192 | 1,000 | 0.8812 | 0.9036 | **0.9617** |

Three iterations were closer on step 1 at both pool sizes. Five were closer at every later sample, including 100 and 500. The [matched learning test](../startup/README.md) found a short-lived benefit on the primary 8K comparison. Keep five as the baseline. The stored momentum is zero at step 1 and shared by all three calculations thereafter. This makes later measurements conditional on identical prior momentum and excludes any error accumulated in different training histories.

## What the comparison measures

At five updates on the exact RMS NVFP4 training trajectory we replay the same local routed SiTU operation three ways. The model supplies the same input, assignment, probability, BF16 source weights and incoming output gradient. Only the local arithmetic differs. MXFP8 uses fresh forward intermediates in its own backward. The FP32 calculation uses batched matrix multiplication and autograd, then rounds each weight gradient to BF16 before passing it to the same optimizer. The FP32 local loss derivative uses the chain rule through the route-weighted sum. We verify it against the full scatter and autograd calculation in the first block.

The three hypothetical updates use independent copies of the same FP32 momentum. Each uses its own per-block clipping coefficient, Nesterov lookahead and five BF16 Newton–Schulz steps. The original NVFP4 update is the only one committed. Cosine is computed separately for each of the 576 gate, up and down matrices and averaged without weighting by gradient magnitude. A positive scalar RMS normalization cannot change this cosine.

In the table file, grad and look compare the rounded gradient and Nesterov lookahead to their corresponding FP32-derived references. Columns ns3, ns4 and ns5 compare directions after equal numbers of iterations. The two vs5 columns hold the reference fixed at five iterations. The grad_ratio column is a ratio of Frobenius norms. The fp rows compare the reference with itself and show the direction change from stopping earlier. The reported layer numbers are zero-based.

Both 1,000-update runs matched all original training records and checkpoint digests. The independent FP32 master update calculation matched every sampled NVFP4 writeback exactly. The first reference attempt returned strided autograd views. The completed probe rounds directly into contiguous BF16 banks for the optimizer. This is a local calculation conditional on the inputs and optimizer history of one training run per batch size. It cannot estimate the gradient on fresh data or predict the learning effect of a different number of iterations.

## Reproduction

Use the [exact RMS environment](../exact/README.md) on the same two RTX 5090s. The report accepts raw results or the compressed files in this directory.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_situ_muon_alignment "$out" --tokens 4096
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.probe_situ_muon_alignment "$out" --tokens 8192
python -P -m benchmarks.report_situ_muon_alignment "$out" --verify-data
```
