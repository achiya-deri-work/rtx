# Grouping independent Muon matrices for the D512 decoder

[Paired timings and phases](paired.csv) · [Sustained throughput, memory and quality](sustained.csv) · [GPU 0](gpu0.json) · [GPU 1](gpu1.json)

**Grouping improved complete training speed in all 32 paired timing groups.** The five-iteration update matched Torch through 3,000 steps for each seed, precision and dispatch path. The evidence supports using this implementation for further D512 experiments on these HOME 5090s.

| Projection | Dispatch | GPU 0 ms stock → grouped | Speedup | GPU 1 ms stock → grouped | Speedup |
|---|---|---:|---:|---:|---:|
| MXFP8 | Ordinary | 12.240 → 9.215 | 1.329× | 12.418 → 9.426 | 1.320× |
| NVFP4 | Ordinary | 13.824 → 10.691 | 1.284× | 14.081 → 10.951 | 1.277× |
| MXFP8 | Replay | 8.639 → 7.385 | 1.170× | 8.353 → 7.121 | 1.173× |
| NVFP4 | Replay | 8.388 → 7.151 | 1.173× | 8.118 → 6.902 | 1.176× |

Times are medians across samples. Speedups use paired groups. Under replay, the optimizer phase fell from 4.50–4.69 ms to 3.23–3.41 ms. This accounts for almost the entire replay gain. The optimizer still took 45–48% of the grouped replay step. NVFP4 projections remain faster than MXFP8 in replay and slower in ordinary dispatch.

## Sustained training

Mean steady rate in thousands of targets/s after warmup. Each cell is stock → grouped. Links open the grouped records for that mode.

| GPU / seed | Projection | Ordinary dispatch | CUDA Graph replay | Held-out loss | Accuracy |
|---|---|---:|---:|---:|---:|
| 0 / 711 | MXFP8 | [332.8 → 459.4](direct/mx/dense18/muon/mx-711.json) | [472.7 → 551.9](replay/mx/dense18/muon/mx-711.json) | 0.82507 | 74.796% |
| 0 / 711 | NVFP4 | [295.2 → 393.3](direct/base/dense18/muon/fixed-711.json) | [487.2 → 571.7](replay/base/dense18/muon/fixed-711.json) | 0.83648 | 74.347% |
| 1 / 712 | MXFP8 | [330.2 → 447.8](direct/mx/dense18/muon/mx-712.json) | [488.8 → 572.7](replay/mx/dense18/muon/mx-712.json) | 0.83703 | 74.446% |
| 1 / 712 | NVFP4 | [296.1 → 380.9](direct/base/dense18/muon/fixed-712.json) | [503.0 → 591.7](replay/base/dense18/muon/fixed-712.json) | 0.84110 | 74.323% |

All eight grouped runs matched their stock controls at all 31 evaluations and 30 training windows, including loss, accuracy, clipping counts, gradient statistics, final model and optimizer state hashes and CUDA RNG. This preserves the existing difference between the two projection precisions. Peak allocation across the whole run changed by −1.5 to +30.4 MiB. The largest increase occurred for ordinary NVFP4 on GPU 1. Grouping creates larger simultaneous temporaries, and measured allocator peaks depend on run order.

## Update rule

The [optimizer adapter](../../../../benchmarks/grouped_projection_muon.py) keeps the original FP32 masters, per-matrix momentum, Nesterov direction, decoupled decay, matched-RMS learning rate and five Newton–Schulz iterations. Each decoder layer has seven independent transforms. Q, K, V and O have shape 512 × 512. Gate and up each have shape 1280 × 512. Down is 512 × 1280. Across six layers these become three batches of 24, 12 and 6. A batch never combines two matrices into one orthogonalization.

Momentum and weight operations use Torch foreach. The Newton–Schulz loop uses BF16 batched matrix products with the same coefficients as Torch Muon. Each norm is reduced over its original two-dimensional tensor. In a development check with a batch of twelve transposed gate and up matrices, the first strided Gram product disagreed with separate matrix multiplies in 1,851 BF16 entries. Computing that product separately for each matrix retained the original order. Subsequent row-major products can be batched on the tested build. The original 42 × 5 × 3 matrix-product calls become 3 × 5 × 3 plus 11 extra for that first Gram, or 56. This counts Torch matrix-product calls, not device kernels.

The first step initializes momentum through the stock optimizer. Later steps re-read the current gradient and state tensors. AdamW still handles all remaining parameters. This benchmark adapter bypasses the stock Muon step hooks during grouped steps. It is restricted to this experimental training harness. Other shapes, library versions, matrix layouts and compiler modes need their own parity checks.

## Protocol

The [18.23M model](../duration/protocol.md) uses NVFP4 SiTU, BF16 attention with QK norm, and either MXFP8 or direct NVFP4 QKV and O projections. Each update processes eight sequences of 512 targets. The control uses stock Torch Muon. Deterministic execution and Torch 2.15.0+cu132 match the [original five-iteration study](../muon_replay/README.md). GPU 0 uses seed 711 and GPU 1 uses 712.

The [interleaved comparison](../../../../benchmarks/profile_grouped_projection_muon.py) measures full training updates including the optimizer, global clipping, master gradients and the BF16 weight copy. Both paths compile the model with fullgraph Inductor. Ordinary dispatch submits each step directly. Replay captures the entire update after eight warmup steps. Each timing sample averages eight consecutive updates, including fresh token inputs. There are 16 samples per arm, split across ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. GPU 1 reverses the labels. Speedup uses the reciprocal median of grouped-to-stock group median ratios. Tail statistics describe these sample means. Phase timings use a separate 16-sample run with two warmups. The recorded adamw phase includes both optimizers.

The [longer comparison](../../../../benchmarks/train_grouped_projection_muon.py) reuses archived deterministic stock trajectories and trains each grouped arm from initialization. Each sees 12,288,000 ordered training targets and evaluates on 65,536 held-out targets every 100 updates. The steady rate excludes evaluation and the first 100 updates. Peak allocation includes warmup. Historical timing comparisons can include changing clocks and host load. The fresh interleaved measurements are the primary evidence of speedup.

## Reproduce

Run each seed on its original HOME board in a fresh directory. The stored records can be audited on CPU with the final report command. The linked training records use the same directory structure as the output.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.train_grouped_projection_muon "$out" --seed $((711+gpu)) &
done
wait
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_grouped_projection_muon "$out/gpu0.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.profile_grouped_projection_muon "$out/gpu1.json" --reverse
python -m benchmarks.report_grouped_projection_muon "$out"
python -m pytest -q tests/test_grouped_projection_muon.py tests/test_muon_projection_replay.py
```
