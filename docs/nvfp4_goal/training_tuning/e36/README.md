# H128 SiTU layer selection on two RTX 5090s

Both GPUs picked the fastest measured forward plus backward plan for each expert type. The routed plan already matched the [E36 reference](../../e36/README.md). The shared expert improved by 29.7–30.1% in isolation. This study compares schedules within NVFP4. The speedups below use the previous E36 schedules as the denominator for throughput.

## Layer configuration

```python
layer = rtx.BalancedMoE(
    768, 36, 128, top_k=6, shared_hidden_features=768,
    backend="nvfp4_situ_eden", device="cuda", autotune="off",
    situ_route_gradient="hidden", situ_rotation_size=16,
    situ_square_weights=True, situ_fixed_weight_scale=True,
    situ_shared_rotation_size=16,
)
policy = rtx.AutotunePolicy.preset("quick", max_trials=8, max_seconds=120)
layer.autotune_(x, tuning_policy=policy, output_dir="./cache")
```

Use a contiguous BF16 input of shape `[7680, 768]` for a single routing pool. The 120-second limit per component allows cold compilation within an eight-trial search. The router stays fixed. Each fresh process reloaded both winners without appending a trial. The [layer guide](../../../situ_experts.md) describes the independent numerical options.

## Independent timing

| GPU | Expert | Reference µs | Selected µs | Speedup | Fastest groups |
|---|---|---:|---:|---:|---:|
| 0 | Routed | 373.82 | 373.82 | 1.000× | 4/4 |
| 1 | Routed | 363.48 | 363.48 | 1.000× | 4/4 |
| 0 | Shared | 277.10 | 213.61 | 1.297× | 4/4 |
| 1 | Shared | 268.31 | 206.24 | 1.301× | 4/4 |

The routed winner was the sixth trial, with the gate bank overlapping the input scan. Shared trial five used the paired wide derivative and 64×64×256 joint transpose. Each GPU screened eight plans per component on a fresh cache. All 32 trials passed. The [replay](../../../../benchmarks/replay_situ_layer.py) used independent inputs and assignments, fullgraph Inductor and separate CUDA Graphs for forward and backward. It also included the original shared schedule. Capture order was reversed on the second GPU. Each group measured four samples of twelve forward and backward calls per plan, alternating order, with four seconds between groups. Times are medians over the sixteen samples. One seeded replay per plan matched outputs and gradients at zero measured relative L2 error and matched RNG progression.

[GPU 0 search](adamw/selection.json) · [GPU 0 replay](adamw/replay.json) · [GPU 1 search](muon/selection.json) · [GPU 1 replay](muon/replay.json)

## Matched training

The [driver](../../../../benchmarks/check_situ_layer.py) transfers the exact schedules selected by BalancedMoE to the existing E36 packed-parameter training harness. This preserves the optimizer's parameter layout and order. Direct layer integration, constrained routing and frozen inference have separate tests.

Six D768 blocks, 89M total parameters, 35.9M active, RMS prenorm, QK normalization, BF16 attention and NVFP4 projections. Each of seeds 711–713 used 600 updates on 4,608,000 TinyStories byte targets with 122,880 disjoint validation targets every 100 steps. Initial parameter, token and split hashes match within each pair. Seed 712 ran selected first. Throughput covers steps 101–600 including the optimizer. Sequential training timings are supporting evidence for the interleaved layer measurements.

| Optimizer | Schedule | Native loss | Accuracy | Common BF16 loss | k targets/s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|
| AdamW | Reference | 0.95988 | 70.359% | 0.95798 | 398.7 | 3.106 |
| AdamW | Selected | 0.96052 | 70.360% | 0.95816 | 406.3 | 3.110 |
| Muon + AdamW | Reference | 0.87573 | 72.888% | 0.87112 | 287.6 | 2.776 |
| Muon + AdamW | Selected | 0.87596 | 72.842% | 0.87285 | 292.5 | 2.782 |

All six pairs ran faster with the selected schedules. The average paired gain was 1.90% with AdamW and 1.70% with Muon. The routed selections are identical, so the change comes from the shared schedule. Training traces differ despite agreement on the isolated replay. All runs remained finite through step 600.

[Paired results](summary.json) use the [E36 protocol](../../e36/protocol.md) for a short-run screen. The archived full MXFP8 seeds supply only the margins. Both reference and selected runs here use fixed outer NVFP4. The limits are one-sided 95% bounds on selected minus reference.

| Optimizer | Loss upper bound | Allowed increase | Accuracy lower bound | Allowed decrease | Result |
|---|---:|---:|---:|---:|---|
| AdamW | +0.00373 | 0.00414 | −0.174 pp | 0.033 pp | Accuracy inconclusive |
| Muon + AdamW | +0.00210 | 0.00461 | −0.138 pp | 0.187 pp | Both pass |

The AdamW mean accuracy changed by +0.0008 percentage points. Three seeds leave more uncertainty than the narrow accuracy margin allows. Keep the numerical policies opt-in. This comparison does not establish parity with full MXFP8.

## Reproduce

Use Torch 2.15.0+cu132, CuTe DSL 4.9 and the same local TinyStories training shard. Start in the repository root with a new output directory. Each selection and reload uses a separate process. The training order alternates by seed. Use GPU 0 for AdamW and GPU 1 for Muon, as in these measurements.

```bash
set -e
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for device in 0 1; do
    export CUDA_VISIBLE_DEVICES=$device
    opt=adamw
    flags=()
    if [ "$device" = 1 ]; then
        opt=muon
        flags=(--reverse)
    fi
    python -m benchmarks.check_situ_layer "$out/$opt"
    python -m benchmarks.check_situ_layer "$out/$opt" --opt "$opt" --seed 711
    python -m benchmarks.replay_situ_layer "$out/$opt" "${flags[@]}"
    python -m benchmarks.check_situ_layer "$out/$opt" --opt "$opt" --seed 712 713
done
python -m benchmarks.report_situ_layer "$out" > "$out/summary.json"
```

To audit the saved measurements without a GPU, run `python -m benchmarks.report_situ_layer docs/nvfp4_goal/training_tuning/e36`.
