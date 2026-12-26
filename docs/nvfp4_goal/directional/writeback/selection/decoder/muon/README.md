# Expert Muon on the 49M E32 decoder

[Expert update RMS](rms/README.md) measures the actual FP32 steps and compares optimizer implementations with the same gradients. [Explicit RMS 0.2](rms/exact/README.md) tests per-matrix normalization.

[Forward and backward precision](directions/README.md) isolates the two paths using the same 4K and 8K controls. [View all four learning curves](directions/index.html).

[Post-warmup clipping](clip/README.md) removed nearly all clipping outside the routed experts but widened the 8K E32 loss gap on all three seeds. Keep the limit at 1.0.

[Learning curves and optimizer comparison](index.html) · [Scores](scores.csv) · [Paired means and spread](summary.csv) · [Pre-clip gradient norms](norms.csv) · [Per-layer decisions](selections.csv) · [Protocol](protocol.md)

## Does expert Muon change the NVFP4 penalty?

**Changing only the routed experts to Muon reduced native validation loss in both formats on every seed at each pool size. MXFP8 benefited more in all six paired comparisons.** The independent NVFP4 schedules reproduced all 6,000 selected training updates and 60 checkpoint records exactly. Both 5090s completed all three arms on three seeds with no detected nonfinite state or delayed-scale violation.

These are three-seed means after 1,000 updates. Each difference is routed NVFP4 minus routed MXFP8. The loss spread is the sample standard deviation across paired seeds, in nats per byte.

| Tokens | Optimizer on experts | NVFP4 loss | MXFP8 loss | Difference ± SD | NVFP4 accuracy | MXFP8 accuracy |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | AdamW | 0.97670 | 0.97416 | +0.00254 ± 0.00205 | 69.692% | 69.750% |
| 4,096 | Muon | 0.96172 | 0.95672 | +0.00500 ± 0.00149 | 70.302% | 70.423% |
| 8,192 | AdamW | 0.90876 | 0.91213 | −0.00337 ± 0.00827 | 71.834% | 71.783% |
| 8,192 | Muon | 0.89888 | 0.89440 | +0.00447 ± 0.00084 | 72.044% | 72.248% |

Muon widened the paired loss gap by 0.00246 ± 0.00126 at 4K and 0.00784 ± 0.00764 at 8K. The magnitude at 8K depends on seed 733, which contributed a 0.01633 increase. The other two differences were 0.00155 and 0.00564. These short studies have no preset equivalence margin. The two pool sizes consumed different amounts of training data.

Averaging steps 800, 900 and 1,000 gives Muon gaps of +0.00487 and +0.00436. At the endpoint, changing evaluation to common BF16 leaves +0.00472 at 4K and +0.00402 at 8K, or 94% and 90% of the native loss gaps. Most of the difference persists in the learned weights. This test cannot distinguish forward error during training from an effect of the backward estimator or an interaction with the optimizer.

## Where clipping occurred

The largest norm of any routed pair was 0.1642, below its unit threshold. No routed pair exceeded one. For the separate group of all other parameters, the following counts cover 3,000 steps per cell. The checks use pre-clip norms above one.

| Tokens | Optimizer on experts | NVFP4 | MXFP8 |
|---:|---|---:|---:|
| 4,096 | AdamW | 53 | 54 |
| 4,096 | Muon | 514 | 519 |
| 8,192 | AdamW | 45 | 47 |
| 8,192 | Muon | 327 | 357 |

The other parameters experienced more frequent clipping under expert Muon in both precisions. Its similar frequency across formats at 4K makes the count alone a poor explanation of the precision gap. A direct test would have to hold the optimizer fixed and change the clipping policy. The E128 model uses global clipping, so these counts only describe this decoder.

## Controlled comparison

We reused the [matching AdamW study](../README.md). Each pair uses the same model initialization, sequence order, targets, GPU, precision and clipping groups. The first training loss, accuracy and every pre-clip norm must match before the optimizer can change any weight. The report checks RNG hashes at each subsequent 100-step boundary. We held the learning rate fixed. This design isolates an optimizer change at that rate and cannot identify the best learning rate for either optimizer.

The routed experts use exact five-step Muon. Each of the 32 experts contributes two separate 128 × 512 matrices for gate and up and a 512 × 128 matrix for down. The solve uses a 128 × 128 Gram matrix per logical matrix. A captured update clips each block's routed gradients together before momentum. The other parameters share a separate clip and stay on AdamW. QKV, output and the shared expert all use MXFP8. Only the routed SiTU operations switch precision. For common BF16 evaluation we copy the master weights into a BF16 view and evaluate all projections and experts in BF16.

The D512 solver passed the batched Torch comparison on gate/up and down in both publication modes. Separate and grouped writers matched the reference optimizer's FP32 masters and momentum, and an independent post-update pack produced identical bytes in both orientations. Tests cover tiny gradients, zero gradients, changing peaks, sticky violations and restoration.

## Autotuning

Each device used an independent [Muon context](../../../../../../../rtx/autotune/situ_expert_muon.py). A cold search compared six complete expert updates in four interleaved groups separated by four seconds. Search time was 25.3 seconds for 4K and 25.2 seconds for 8K, including setup and pauses. Fresh-process lookup took roughly 1 ms before graph construction. Each block then checked the cached choice against the other five resident graphs. A challenger needed a median advantage over 0.2% and wins in at least three of four groups. Confirmation reversed timing order and changed replay seeds on the same allocations.

| Tokens | Cached choice | Winners on the six resident graphs | Maximum gap with cache alone | Maximum gap after recheck |
|---:|---|---|---:|---:|
| 4,096 | Grouped restoration | Four grouped direct maxima, two grouped restoration | 0.59% | 0.097% |
| 8,192 | Per-bank gate | Two per-bank direct maxima, two grouped direct maxima, one grouped restoration, one per-bank gate | 2.90% | 0.098% |

The selected graph had the fastest confirmed median on 10 of 12 layers. The two misses fell within the 0.2% retention threshold. The optimizer matters to the key because it changes the complete update being timed. The timing samples use supplied routes. Live training uses the actual router and checks numerical behavior. The eager driver and copies around each captured subgraph make the training clocks unsuitable for comparing throughput.

## Reproduce

From the RTX root, run `bash docs/nvfp4_goal/directional/writeback/selection/decoder/muon/reproduce.sh` in the [audited environment](../../../../method.md) with both HOME devices idle. A new scratch folder holds the two cold caches and the raw records. Rebuild the report from the archived records with `PYTHONPATH="$PWD" python -P -m benchmarks.report_situ_bound_muon --verify-data`. Omit the last flag to skip rehashing the local TinyStories file.

[Training driver](../../../../../../../benchmarks/train_situ_bound_muon.py) · [D512 writer](../../../../../../../benchmarks/situ_e32_muon.py) · [Verification tests](../../../../../../../tests/test_situ_e32_muon.py)
