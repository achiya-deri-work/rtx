# Dense SiTU-GLU convergence after tile specialization

[Interactive training and validation curves](dense_situ_convergence/index.html) · [Primary runs](dense_situ_convergence/runs.json) · [Paired differences](dense_situ_convergence/summary.json) · [GPU crossover](dense_situ_convergence/swap.json)

## Primary comparison

All four recipes trained the same 18,233,088-parameter causal byte decoder on TinyStories. Each received 3,000 optimizer updates of 8 sequences × 512 next-byte targets, or 12,288,000 targets per run. Seeds 711, 712 and 713 varied initialization and stochastic draws. Initial parameter, train and validation hashes matched across arms for each seed. All seeds shared the same contiguous data order. The disjoint validation tail contains 65,536 targets, evaluated every 100 steps.

| MLP recipe | Final validation loss | Final accuracy | Last five loss | Last five accuracy | Last five common loss |
|---|---:|---:|---:|---:|---:|
| BF16 | 0.93314 | 71.530% | 0.90090 | 72.272% | 0.90090 |
| Regional NVFP4 forward, MXFP8 backward | 0.92914 | 71.528% | 0.89832 | 72.328% | 0.89695 |
| Previous NVFP4 both ways | 0.91466 | 71.987% | 0.88502 | 72.772% | 0.88356 |
| New NVFP4 both ways | 0.92010 | 71.823% | 0.88974 | 72.616% | 0.88820 |

The first four columns use each recipe's native forward. The last column re-evaluates each run's own weights with all MLPs in BF16. The last five measurements cover steps 2,600–3,000, all on the same validation targets. Treat seeds as the independent units. In particular, the shared swings in validation loss make the final step sensitive to the exact stopping point. Mean loss at step 2,500 was 0.86113 for BF16 and 0.85259 for the new schedule.

| Seed | New minus BF16 loss | New minus MXFP8 backward loss | New minus previous NVFP4 loss |
|---|---:|---:|---:|
| 711 | −0.03634 | −0.01935 | −0.00297 |
| 712 | −0.01363 | −0.01872 | +0.01566 |
| 713 | +0.01084 | +0.01093 | +0.00364 |
| Mean | −0.01304 | −0.00905 | +0.00544 |
| Sample standard deviation | 0.02359 | 0.01731 | 0.00944 |

Each column compares final native loss at matched data. The direction changes with seed. These results support short-run stability. Three seeds cannot establish superiority or rule out small quality differences.

## Stability

Mean pre-clip gradient norm across the last 500 updates ranged from 0.530 to 0.532 across the four arms. Across all 9,000 updates per arm, 7.62% clipped for BF16, 7.93% for MXFP8 backward, 7.99% for previous NVFP4 and 8.08% for new NVFP4. The new schedule had zero clipped steps over the last 500 updates for all three seeds. All logged values were finite.

## Repeating on opposite cards

GPU 0 ran new NVFP4 and MXFP8 backward. GPU 1 ran previous NVFP4 and BF16. We then swapped cards and repeated all three seeds for both NVFP4 schedules. These are repeats of the same seeds, giving 18 runs and three independent initializations. We averaged each seed's two runs per NVFP4 schedule before comparing.

| Across both GPU assignments | Final loss | Final accuracy | Last five loss | Last five accuracy | Last five common loss |
|---|---:|---:|---:|---:|---:|
| Previous NVFP4 | 0.92553 | 71.643% | 0.89569 | 72.419% | 0.89416 |
| New NVFP4 | 0.92888 | 71.573% | 0.89584 | 72.439% | 0.89427 |

The new schedule finished 0.00335 higher on loss and 0.070 percentage points lower on accuracy. Averaged over the last five validations, the differences were +0.00015 loss and +0.020 percentage points accuracy. Seed 712's final gap went from +0.01566 to −0.00383. The small separation across the last five evaluations supports keeping the faster schedule for this decoder. The crossover does not isolate card effects from ordinary run-to-run variation.

## First-update check

Using the first real minibatch for each seed, we reset initial parameters and randomness and compared the new and previous schedules. Each comparison included a second run of the previous schedule as a repeatability check. All runs had matching starting parameters, identical loss within each comparison, and matching final CUDA RNG states.

With [default attention on GPU 1](dense_situ_convergence/step.json), compiled raw gradients differed by 0.73–1.13% relative L2 across schedules. Repeating the previous schedule alone gave 1.10–1.25%. Corresponding AdamW update differences were 8.63–12.13% and 11.25–13.28% respectively. These are differences at the first update. The previous schedule itself does not produce a deterministic comparison under this setup.

In a separate eager diagnostic with PyTorch SDPA forced to its math backend, pre-clip gradients, post-clip gradients and updated FP32 masters matched elementwise for all three seeds on [GPU 0](dense_situ_convergence/math.json) and [GPU 1](dense_situ_convergence/math1.json). The diagnostic implicates the default attention path in the observed variation. It does not identify a specific instruction or establish identical optimizer trajectories over training. All learning runs used the ordinary attention dispatch.

## Reproduction

The [training harness](../benchmarks/train_dense_situ.py) uses six layers, width 512, eight attention heads, RoPE, tied embeddings and SiTU-GLU width 1280 with caps 4 and 25. BF16 parameters use FP32 master weights and fused AdamW with constant learning rate 0.0003, betas (0.9, 0.95), weight decay 0.1 and global gradient clipping at 1. Training uses fullgraph Inductor without automatic CUDA graphs. The selected schedule uses the [striped gate, refined rotation and 64×128 gradient tiles](dense_situ_tiles.md). The previous and new schedules use the same paired RHT-128 MS-EDEN recipe with stochastic rounding. The MXFP8 control also changes the forward scaling and saved state.

The original token file was training_data/tinystories-train-00000.byte_tokens.npy, SHA-256 `0bbcece76b143c202d308a5957f67b75d1002355074947a7cf6d84de59a441ef`. The runs used two RTX 5090s with Torch 2.15.0+cu132 and CuTe DSL 4.9. Run the commands below in a fresh output directory, using the default seeds 711–713.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_dense_situ eden "$out/new" --steps 3000 --plans docs/dense_situ_tiles/selected.json
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_dense_situ eden "$out/old" --steps 3000 --plans docs/dense_situ_reprofile/plans.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_dense_situ mx "$out/mx" --steps 3000
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_dense_situ bf16 "$out/bf16" --steps 3000
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_dense_situ eden "$out/new_swap" --steps 3000 --plans docs/dense_situ_tiles/selected.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_dense_situ eden "$out/old_swap" --steps 3000 --plans docs/dense_situ_reprofile/plans.json
```
