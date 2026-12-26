# How projection precision changes a Muon update

[Per-stage measurements](updates.csv) · [Restored snapshot checks](snapshots.csv) · [Paired training results](pairs.csv) · [Training curves](trajectory.csv)

**Keep five Newton–Schulz iterations.** Three iterations on Q/K/V/O made MXFP8 9.8% faster and NVFP4 10.1% faster in complete-update replay. Loss rose and accuracy fell on every seed for both formats. The NVFP4 minus MXFP8 loss gap shrank from 0.00511 to 0.00159 because MXFP8 degraded more.

| Projection precision | Iterations | Held-out loss | Accuracy | Common BF16 loss | Late equal-time loss | k targets/s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MXFP8 | 5 | 0.83033 | 74.701% | 0.82774 | 0.78192 | 480.9 | 0.452 |
| MXFP8 | 3 | 0.83973 | 74.349% | 0.83622 | 0.79250 | 528.3 | 0.452 |
| NVFP4 | 5 | 0.83544 | 74.475% | 0.83132 | 0.79283 | 495.1 | 0.389 |
| NVFP4 | 3 | 0.84132 | 74.329% | 0.83763 | 0.80724 | 544.9 | 0.397 |

The equal-time metric spans different portions of the ordered stream. Held-out loss is nonmonotonic, so the endpoint alone is sensitive to the last batch. The last five **equal-step** losses also favored five iterations, by 0.00855 for MXFP8 and 0.00574 for NVFP4. These conclusions cover one learning rate and model. They do not qualify the earlier NVFP4 policy for matched quality.

## One-step comparisons

Take the same trained state, batch and random stream. Change only QKV and O precision. The numbers are median relative L2 differences from the all-MXFP8 projection reference across logical Q, K, V and O matrices. The other layers retain their original precision. These are differences in **updates**, not relative changes in the whole weight or the loss.

| Intervention at step 2,800 | Raw gradient | After clipping | Momentum | Nesterov | NS3 | NS5 | Visible BF16 change with NS5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NVFP4 forward only | 35.6% | 35.6% | 11.3% | 20.2% | 23.4% | 35.6% | 54.4% |
| NVFP4 dX only | 14.5% | 14.5% | 4.5% | 8.0% | 9.2% | 13.1% | 32.8% |
| NVFP4 dW only | 11.3% | 11.3% | 3.5% | 6.3% | 10.6% | 20.7% | 40.6% |
| NVFP4 dX and dW | 18.1% | 18.1% | 5.5% | 9.9% | 13.6% | 24.0% | 44.0% |
| NVFP4 forward, dX and dW | 38.7% | 38.6% | 12.3% | 21.8% | 27.0% | 42.5% | 60.2% |
| Different rounding draws, MXFP8 projections | 14.7% | 14.7% | 4.6% | 8.2% | 9.6% | 13.4% | 33.0% |
| Adjacent batch, MXFP8 projections | 127.2% | 127.2% | 41.6% | 73.9% | 77.8% | 89.1% | 92.4% |

Forward alone caused the largest shift. Switching only dW moved the Nesterov direction less than switching only dX, but moved the five-iteration Newton–Schulz result more. At step 600 the corresponding dW and dX differences after five iterations were 23.1% and 12.1%. The interventions interact, so the percentages cannot be added.

At step 2,800 the joint NS5 difference was 44.1% on MXFP8-trained snapshots and 41.2% on NVFP4-trained snapshots. The median cosine was 0.910 across the two origins. Even the unchanged SiTU projections had a 37.2% NS5 difference from changed activations and upstream gradients. A large batch-to-batch difference gives context for those magnitudes. It cannot exclude systematic quantization bias.

## How the probe works

The [snapshot driver](../../../../benchmarks/save_projection_states.py) retrained two D512 controls on each of two HOME 5090s. Seed 711 ran on GPU 0 and 712 on GPU 1. Each trained an MXFP8 and a direct NVFP4 projection model. Both retain NVFP4 SiTU, BF16 attention, FP32 masters, RMSNorm and QK normalization. All four runs used the [3,000-step recipe](../duration/protocol.md). Ordinary training reproduced initial weights, held-out step zero and the ordered data. Subsequent trajectories differed from the earlier runs. The snapshot scores refer to these fresh runs only.

At steps 600 and 2,800 we saved FP32 masters, the Muon momentum buffers, AdamW state, and CUDA RNG. All eight restores matched their own BF16 weight digests and full native and common BF16 validation scores exactly. Each snapshot supplied four consecutive batches of 4,096 targets, evaluated independently without advancing the state. Results at a given step pool 384 logical projection matrices per intervention, or 288 for adjacent-batch differences. This is repeated measurement on two seeds.

The [diagnostic](../../../../benchmarks/probe_projection_updates.py) executes both projection paths eagerly and chooses forward, dX and dW independently. Three-bit arm IDs in the CSV are in that order, with 1 for NVFP4 and 0 for MXFP8. The reference 000 still runs the discarded NVFP4 path, so the other stochastic kernels see the same draw positions. The rounding control changes the stream for the whole reference graph, including the stochastic SiTU gradients. The batch control holds draws constant.

Deterministic backward is required. Without it, the dW-only intervention also changed upstream gradients, failing the isolation check. The reported runs passed a repeated reference at every snapshot, the dW-only upstream check on every batch, identical RNG progression across the eight cells and unchanged loss when switching only derivatives.

The optimizer starts from cloned state every time. It clips globally, splits Q/K/V and gate/up, updates momentum, applies Nesterov and takes a real Torch Muon step. AdamW covers the remaining parameters. The reconstruction of each FP32 master update from the five-iteration transform, decay and adjusted LR must match Torch exactly. The CSV also includes three iterations on the same Nesterov input and five iterations on plain momentum. The visible delta subtracts the BF16 copies before and after the step. Rounding a small delta across a BF16 boundary can move this metric substantially.

## Training protocol

The [training ablation](../../../../benchmarks/projection_ns_study.py) preserves every parameter and its logical split. It changes only the Q, K, V and O parameter groups from five to three Newton–Schulz iterations. Gate, up and down keep five. The Torch Muon recipe uses Nesterov momentum 0.95, match-RMS AdamW scaling, learning rate 0.0003, weight decay 0.1 and global clip 1. No learning-rate retuning or direction renormalization was applied. Changing iteration count also changes singular-value scaling.

Use four seeds, two projection precisions and both iteration counts. The 18.23M D512 decoder consumes 4,096 targets per update and 12,288,000 total. The two projection policies use identical NVFP4 SiTU and BF16 attention. Every run uses deterministic complete-step CUDA Graph replay. Seeds 711 and 712 reuse their [five-iteration replay controls](../muon_replay/README.md). The other twelve training runs are fresh. All four arms within each seed must match initial weights, ordered tokens, board, final RNG hash and step-zero common score. Within a projection precision they must also match initial native scores.

The [report](../../../../benchmarks/report_projection_ns.py) includes optimizer time after step 100, excluding validation. For each seed the four-arm horizon is the shortest observed training time. We interpolate native validation at that time. The late-time metric uses the mean of the last five matched horizons. This differs from the two-arm comparisons in pairs.csv. A noisier or slower reference can narrow a paired gap, so inspect absolute loss and accuracy in [endpoints](endpoints.csv) and [means](means.csv). The legacy base label means direct NVFP4. The early ordinary-dispatch snapshots are a separate experiment from this deterministic training comparison.

## Reproduce

Use fresh output directories, the TinyStories training cache, and both HOME GPUs in their original order. The snapshot driver writes about 1.1 GiB of local state. The CSVs contain aggregate diagnostics and hashes. No model weights or text are included.

```bash
d=$(mktemp -d)
controls=docs/nvfp4_goal/projection_direct/duration
old=docs/nvfp4_goal/projection_direct/muon_replay
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.save_projection_states "$d/states" "$controls" --seed $((711+gpu)) &
done
wait
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.probe_projection_updates "$d/states" --seed $((711+gpu)) &
done
wait
python -m benchmarks.report_projection_updates "$d/states"
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.projection_ns_study "$d/study" "$controls" "$old" --shard "$gpu" &
done
wait
python -m benchmarks.report_projection_ns "$d/study" "$controls" "$old"
```
