# Dense NVFP4 SiTU-GLU convergence with joint scale reductions

Both schedules converged over 3,000 updates. The [joint reduction schedule](dense_situ_peaks.md) finished 0.00322 higher in validation loss and 0.197 percentage points lower in accuracy. The loss difference changed sign across seeds. This supports short-run stability for this decoder. Three seeds leave substantial uncertainty about small quality differences.

## Matched results

[All 12 runs](dense_situ_peaks/training.json) include the exact schedules, initial parameter and data hashes, source fingerprints, training loss, gradient statistics and both validation passes every 100 steps. Loss is cross-entropy in nats per next-byte target. Accuracy is top-1 next-byte accuracy. The last five measurements cover steps 2,600 through 3,000.

| Schedule | Final loss | Final accuracy | Last five loss | Last five accuracy | Last five loss with BF16 MLPs |
|---|---:|---:|---:|---:|---:|
| Previous reductions | 0.92604 | 71.735% | 0.89424 | 72.516% | 0.89263 |
| Joint reductions | 0.92926 | 71.537% | 0.89806 | 72.324% | 0.89642 |

Each run was evaluated with its own MLP arithmetic and again with its own weights using BF16 MLPs throughout. The final BF16 evaluation gave losses of 0.92428 and 0.92743 respectively. Most of the difference persisted in this common evaluation.

The table below reports joint minus previous. Each seed averages its two GPU assignments before computing the mean and sample standard deviation. The repeats provide three independent seeds in total.

| Seed | Final loss Δ | Final accuracy Δ (pp) | Last five loss Δ | Last five accuracy Δ (pp) |
|---|---:|---:|---:|---:|
| 711 | −0.01452 | +0.404 | −0.01048 | +0.294 |
| 712 | +0.02318 | −0.876 | +0.02330 | −0.873 |
| 713 | +0.00100 | −0.120 | −0.00136 | +0.003 |
| Mean | +0.00322 | −0.197 | +0.00382 | −0.192 |
| Sample SD | 0.01895 | 0.644 | 0.01748 | 0.608 |

Seed 712 favored the previous schedule on both cards. Seed 711 favored joint reductions on both. The mean final loss difference on GPU 0 was +0.00018 and on GPU 1 was +0.00626. Repeating a seed on a different card also includes ordinary run-to-run variation. For background, see the [earlier repeatability check](dense_situ_convergence.md#first-update-check).

## Training and stability

| Update | Previous validation loss | Joint validation loss |
|---:|---:|---:|
| 0 | 5.69599 | 5.69599 |
| 100 | 1.66974 | 1.67196 |
| 500 | 1.24940 | 1.24278 |
| 1,000 | 0.96856 | 0.96874 |
| 1,500 | 1.01941 | 1.01626 |
| 2,000 | 0.97242 | 0.97099 |
| 2,500 | 0.85664 | 0.85919 |
| 3,000 | 0.92604 | 0.92926 |

All 12 runs completed with finite reported losses and gradient statistics. Across 18,000 updates per schedule, 1,427 previous and 1,438 joint updates clipped. In the final 500 steps per run, mean pre-clip norms were 0.53316 and 0.53279 respectively with zero clipped updates. The large swings shared by the validation curves make the choice of stopping point important.

## Setup

The [training harness](../benchmarks/train_dense_situ.py) used the [previous TMA schedule](dense_situ_pingpong/selected.json) and [joint schedule](dense_situ_peaks/selected.json) for 4096 × 512 × 1280. Only `joint_peaks` changed. Both use NVFP4 in both directions, current-step 1×16 scales, 4/6 selection, alpha 0.5, paired randomized Hadamard rotations, MS-EDEN gradients and batched stochastic draws. The [isolated layer comparison](dense_situ_peaks.md) measured 1.157× forward and 1.058× forward plus backward for this shape. This study measures quality at fixed data consumption.

The six-layer causal TinyStories decoder has 18,233,088 parameters, width 512 and hidden width 1280. Each run consumed 12,288,000 targets in batches of 8 sequences × 512. The 65,536 validation targets came from a disjoint tail. Each seed had identical initial weights, training inputs, validation inputs and step-zero evaluations across schedules. Seeds shared the same data order. The corpus file SHA-256 was `0bbcece76b143c202d308a5957f67b75d1002355074947a7cf6d84de59a441ef`.

BF16 parameters were updated using FP32 master weights, fused AdamW at constant LR 0.0003, betas (0.9, 0.95), weight decay 0.1 and global norm clipping at 1. Training used fullgraph Inductor with automatic CUDA graphs disabled, Torch 2.15.0+cu132 and CuTe DSL 4.9 on two RTX 5090s. The [earlier BF16 and MXFP8 controls](dense_situ_convergence.md) used matching initial weights and data. They are historical context and are excluded from the paired differences.

## Reproduce

Run from the repository root with the token file at `training_data/tinystories-train-00000.byte_tokens.npy`. Each invocation runs seeds 711, 712 and 713 in sequence. GPU 0 starts with joint reductions and GPU 1 with the previous schedule.

```bash
out=$(mktemp -d)
run_situ_schedule() {
    CUDA_VISIBLE_DEVICES="$1" python -m benchmarks.train_dense_situ eden "$out/$2$1" \
        --steps 3000 --plans "docs/dense_situ_$3/selected.json"
}
(run_situ_schedule 0 joint peaks && run_situ_schedule 0 previous pingpong) &
first=$!
run_situ_schedule 1 previous pingpong && run_situ_schedule 1 joint peaks
wait "$first"
```
