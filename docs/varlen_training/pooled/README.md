# Packed bidirectional MoE training

P0–P2 add a second routing policy to [BalancedRouter](../../../rtx/routing.py) and [BalancedMoE](../../../rtx/moe.py). It preserves the training rule of the fixed 1B encoder. Choose it when samples can compete for expert slots. Keep the independent default when a sample needs its own hard quotas.

```python
import torch
import rtx

cu = torch.tensor([0, 513, 513, 544, 1056, 2049], device="cuda", dtype=torch.int32)
x = torch.randn(2049, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
moe = rtx.BalancedMoE(512, 32, 128, top_k=4, shared_hidden_features=256,
                      backend="mxfp8", routing_scope="sequence_sinkhorn_pooled",
                      device="cuda")
y = moe(x, cu_seqlens=cu)
y.float().square().mean().backward()
```

**P0.** Pass the same contiguous int32 offsets to attention and the FFN. Start at 0, end at T, allow repeated offsets, and keep T positive. Recompute FP32 rotary positions at the true boundaries. [The profile driver](../../../benchmarks/profile_packed_batch.py) exercises changes in place with fixed T, slot count and maximum length bound. The fixed-only router rejects explicit offsets. Record the scope in the model recipe and restore it at construction. It has no learned parameters of its own.

**P1.** [Segmented CuTe Sinkhorn](../../../rtx/kernels/routing_pooled.py) targets row mass K and column mass LK/E on each nonempty sequence of length L. A device row map identifies segments. FP32 scores and two FP32 values per row and per segment-column per iteration support the adjoint. At T=51,200, B=100, E=100 and five iterations, scores and factors use 21.87 MiB per layer. The int32 map adds 0.20 MiB when stored separately. The CUDA path supports E ≤ 128, K ≤ min(E,32) and up to 65,535 segments subject to indexing limits. It uses a fixed schedule with configurable thread counts and column groups. Expert tuning remains available. Independent routing search results do not select this solver.

**P2.** One QB and repair pass balances the entire pack. With integral TK/E every expert gets exactly TK/E real rows. Otherwise round T up once to a multiple of E/gcd(E,K), add neutral rows with mass K/E only for hard assignment, and zero their mixture weights. Exact balance then applies to scheduled rows. Use the inverse map to identify real assignments. Set `padding="error"` to require integral aggregate capacity. Aligned full panels keep the scatter. Padded SiTU panels use a gather and can retain token-order quantized inputs for dW. Optimizer-owned MXFP8 rounds physical capacity internally to its 128-row panel. Neither case pads the user-visible residual stream.

## What the router retained

We used the first continuation input from the trained E100 encoder and captured all 12 layers' log affinities. Repartitioning these fixed scores isolates routing. Image-like lengths are a shape stress test on text scores. The following percentages are arithmetic means over layers. Each layer's mass ratio sums across tokens before dividing.

| 100 slots at T=51,200 | Retained mass | Balanced upper bound | Greedy ID overlap | Token P5 | Token P1 | Raw affinity retained |
|---|---:|---:|---:|---:|---:|---:|
| 512 each | 89.891 | 90.024 | 53.33 | 59.88 | 48.68 | 59.21 |
| 0, 63, 704, 1,281 repeated | 89.916 | 90.056 | 53.34 | 59.88 | 48.71 | 59.24 |
| 196, 256, 576, 1,020 repeated | 89.898 | 90.031 | 53.33 | 59.89 | 48.67 | 59.22 |

For post-Sinkhorn mass P and assigned experts A, divide the sum of P over A by the sum over each token's greedy top K. Evaluate before renormalizing selected weights. For any vector of expert prices p and capacity C, the best balanced numerator is bounded by

```text
sum_t sum_topK(P[t] - p) + C * sum(p)
```

The price terms cancel on a feasible assignment, and unconstrained top K can only increase the adjusted sum. Optimizing prices tightens the bound. This limits average headroom to 0.13–0.14 percentage points on these packs. The bound applies only to total mass. Some tokens lose much more. [Per-layer data](quality.json) include token and sequence tails and excess over uniform random selection.

All 36 cases passed against the same QB and repair algorithm fed FP64 reference transport rounded to FP32. We scored both assignments on FP64 mass. Allowed drops were 0.1 percentage points for mass, 0.5 for token P5 and 1 for token P1. Worst drops were below 0.001, 0.011 and 0.023 points respectively. Maximum absolute log-transport error was 1.46e-6 or less. Uniform hard IDs matched the fixed kernel in every layer.

## Router timing

RTX 5090, Torch 2.15.0+cu132, CuTe DSL 4.9.0. Medians in ms for affinity through assignment, metadata and backward. [Samples and tails](router.json) cover 24 interleaved groups of five CUDA graph replays per path on seeded synthetic inputs. The fixed column always uses 512-token samples. Independent routing uses separate hard quotas and streaming quota selection. The pooled paths can cache selection values. These are policy comparisons.

| Workload | Fixed 512 | Segmented pooled | Independent | Independent / pooled |
|---|---:|---:|---:|---:|
| E100 D1024, uniform | 1.889 | 1.972 | 7.772 | 3.94× |
| E100 D1024, ragged | 1.892 | 2.016 | 9.239 | 4.58× |
| E32 D512, uniform | 0.342 | 0.370 | 0.691 | 1.87× |
| E32 D512, ragged | 0.341 | 0.424 | 0.807 | 1.90× |

The E100 bank goes from 5,216 to 2,048 scheduled slots per expert and E32 from 1,504 to 1,024. E32 has 16 slots at T=8,192. Both use K=4.

## Integration

The [2,049-token stack probe](stack.json) changed offsets and FP32 RoPE on a single captured training graph. It used MXFP8 attention with D512, eight heads and E32 H128 experts. All four cases stayed finite through forward, input and parameter gradients and a replay after an optimizer update. These covered MXFP8 with and without optimizer-owned weights, hybrid NVFP4 forward and MXFP8 backward, and NVFP4 SiTU with optimizer-owned weights. Maximum per-tensor replay relative L2 versus a fresh call was below 0.000075 with matched RNG. Attention stayed isolated when companion inputs changed. The MoE branch changed, as expected with shared quotas. [Tests](../../../tests/test_pooled_routing.py) compare internal MXFP8 panel padding against explicit 384-row capacity, including gradients. [Token-save tests](../../../tests/test_packed_token_saves.py) compare SiTU H128 and H256 outputs, gradients and RNG state on full and padded banks.

The 1B encoder used 12 layers, D1024, E100 H256, K4, NVFP4 SiTU experts, optimizer-published weights, Muon, MXFP8 attention and 51,200 real tokens per update. All runs restored the same checkpoint and used identical expert schedules on GPU 0. Times include the optimizer. We dropped five startup steps from each 100-step run. Tokens/s uses total retained wall time. VRAM is device usage at replay end including graph reservations, before cache release.

| Routing and attention | Median ms | P95 | P99 | Tokens/s | VRAM GiB |
|---|---:|---:|---:|---:|---:|
| Fixed, 512 bound, earlier control | 197.72 | 198.41 | 198.63 | 258,918 | 24.51 |
| Segmented, uniform 512 | 197.46 | 198.37 | 198.75 | 259,278 | 24.51 |
| Fixed, uniform 512 with 1,024 bound | 208.41 | 208.94 | 209.18 | 245,768 | 24.51 |
| Segmented, alternating, private scratch | 216.65 | 217.94 | 218.17 | 240,000 | 28.09 |
| Segmented, alternating, shared scratch | 217.01 | 218.42 | 218.90 | 239,477 | 24.18 |

The 512-bound runs agreed exactly on first-step hard IDs, repair rounds and predictions. The first attempt to compare the 1,024-bound path to the 512-bound signature failed. We reran the fixed router with the wider attention configuration. All three 1,024-bound runs agreed exactly on those first-step checks. Training gradients and subsequent trajectories can differ. Every run stayed finite with zero delayed expert scale repairs. The [memory ledger](ledger.csv) attributes 3,256 MiB of the device reduction to the routing graph pools and 744 MiB to ordinary allocator reservations. The [serial scratch checks](route_checks.csv) compared resident, random and perturbed assignments against a separate eager solve. For the alternating run, 72 checks covered 9,216,000 IDs with zero errors.

The alternating stress test resegments the same token stream on every other update, with fresh positions, lengths from 0 to 1,024 and two fixed groups of 50 slots and 25,600 tokens each. This changes visible context and attention work. Its throughput includes table copies. It checks graph reuse and numerical health. It cannot establish convergence on a naturally packed dataset. The [P3–P4 follow-up](../wide/README.md) qualifies 256-slot CuTe calls, unaligned direct projections and distribution-aware tuning. The public MoE accepts uneven totals independently of those attention limits.

[Step summaries](steps.csv) · [Raw samples and signatures](measurements.json.gz) · [Memory ledger](ledger.csv) · [Graph allocations](graphs.csv) · [Saved tensors](saves.csv) · [Phases](phases.csv)

## Reproduction

Run from the repository root on a supported GPU.

```bash
export PYTHONPATH="$PWD" RTX_ROUTING_HARD_CACHE_ENTRIES=32
export PYTORCH_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m benchmarks.benchmark_pooled_routing
python -m pytest -q tests/test_pooled_routing.py tests/test_packed_token_saves.py \
  tests/test_sinkhorn_factors.py tests/test_sequence_history.py \
  tests/test_serial_routing_workspace.py tests/test_routing_varlen.py
```

The model probes additionally need the original checkpoint, data, cached schedules and continuation manifest. See [profile driver](../../../benchmarks/profile_packed_batch.py). Use separate output folders with matching nv-cache copies. Add `--steps 100 --vram --stage-inputs --save-tokens --panels auto --backward 29 --inverse 2 --sinkhorn-history factors`. For the standard grouped path use `--joint`. For alternating lengths use `--segmented-routing --ragged-replay` without joint attention. Reuse that run's signature with `--signature PATH --vram-share-route` for shared scratch. The fixed-router control for this pair uses `--loose-bound` in place of the two segmented flags. For a score fixture use `--segmented-routing --routing-fixture` on the standard uniform path, then run `python -m benchmarks.audit_pooled_routing RUN_DIR quality.json --ceiling` with SciPy installed. The fixture and model weights stay local.
