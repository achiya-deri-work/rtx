# SiTU gate exchange on H128 experts

On E32, top-4, D512 and 4,096 local tokens, switching from the previous ping-pong gate to a warp-local exchange improved the complete forward pass by **7–8%** and forward plus backward by **2–3%**. Switching the gate has little effect on backward. This still misses the 1.35× target against full MXFP8. The [training scorecard](../coverage.csv) remains at 19/30.

## Which part helped?

The TMA control writes 128 × 64 FP32 activations into shared memory and reads them back after a CTA barrier. The new gate changes how CuTe assigns columns to warps. Four neighboring lanes hold all the values for four 1×16 groups. Two rounds of shuffles give each lane one group. This removes 32 KiB of shared scratch and the exchange barrier. Both paths use the same packed weights, FP32 SiTU, scale selection, BF16 training saves and 4/6 rounding. A frozen layer can change plans without repacking or storing a second copy.

[GPU 0](prod0b.json) and [GPU 1](layerlog1.json) used the same [gradient scatter and transpose](../gradient_tiles/README.md), fixed routes, dynamic weight scans and FP32 weighted combine. Each baseline received an independent four-group comparison. Times in µs are the medians of each arm. Speedups use group ratios.

| GPU | Previous ping-pong → register F | F gain | B gain | F+B gain | F vs MXFP8 | B vs MXFP8 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 55.14 → 50.96 | 1.082× | 0.999× | 1.029× | 1.066× | 1.002× |
| 1 | 53.05 → 49.62 | 1.070× | 0.995× | 1.022× | 1.053× | 1.003× |

**Most of the gain is available with the existing TMA schedule.** A separate comparison changed only the exchange against that stronger control. The register gate measured 1.002× forward and 1.000× combined on [GPU 0](tma0.json), 1.003× forward and 0.996× combined on [GPU 1](tma1.json). Neither GPU showed a consistent training advantage over TMA. The 32 KiB saving alone does not justify a default change.

The first eight trials of the [GPU 0 tuner](gatefirst0.json) and [GPU 1 tuner](gatefirst1.json) chose the new schedule on E32, and on E64 D1024 on GPU 1. On E32 the trial medians for register vs TMA differed by less than 0.4 µs. Treat small differences in first-hit timing as uncertain. Both cached selections and the CUDA random state were checked. The initial schedule stays unchanged. The square-weight training tuner pairs the register option with direct gradient scatter when eligible and prioritizes it at capacities up to 512. The frozen tuner can choose it with gather or either scatter.

## Packed inference

The two GPUs disagreed at the 1,536-token boundary. On E36, top-6, D768 the logical register mapping reached [1.377× on GPU 1](frolog1.json) in four of four groups and [1.333× on GPU 0](frolog0.json) in zero of four. The integrated [GPU 0 repeat](inf0.json) measured 1.334×. Keep this shape below target. At 512 tokens E32, the new gate was 1.077× faster than TMA on GPU 0 and 1.079× MXFP8. At 1,024 tokens the two gates tied. Frozen numbers include input packing, fixed-route expansion, gate, down projection and reduction. They exclude the router, shared expert and snapshot construction.

A [physical weight permutation on GPU 1](frozreg1b.json) reached 1.452× MXFP8 at 1,536 tokens but [GPU 0](frozreg0.json) still reached only 1.334×. Changing the stored order would tie a snapshot to one gate or require extra storage. The [dynamic pack trial](layerreg0b.json) also gained less than 1% in E64 forward. This layout remains a benchmark.

## Controls and reproduction

[All comparisons and p50, p95 and p99](layers.csv). The control is NVFP4 for rows marked original (TMA in the direct comparisons and all inference tests, otherwise the prior schedule), and all MXFP8 products for rows marked mx. Each pair uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Each arm has 16 observations averaging 16 training or 64 inference replays. Each training pair replays three changed inputs, weights and upstream gradients and checks exact output, all gradients and CUDA random state. Inference checks three changed inputs with each snapshot retained for the lifetime of its graph.

The [two-stage overlay](overlay0.json) reused dead TMA stages. The [bank remapping and deeper pipeline](stripe1.json) also tested four stages. Neither gave a useful consistent win. [Physical](register0.json) and [logical](logical0.json) register exchanges were screened on five H128 shapes. Isolated samples time only the gate with prepacked random operands. Each candidate reproduced the original bytes across three input changes. These screens do not determine the full-layer score.

Run from the repository root with an empty output folder and an idle HOME RTX 5090. Training and inference indices refer to different shape tables. GPU 1 used the logical prototype before registration. Use the same logical flag for the integrated path.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_gate_overlay "$out/overlay0.json" 5 0 1 6 3
python -m benchmarks.probe_situ_gate_overlay "$out/stripe1.json" 5 0 1 6 3 --suite stripe
python -m benchmarks.probe_situ_gate_overlay "$out/register0.json" 5 0 1 6 3 --suite register
python -m benchmarks.probe_situ_gate_overlay "$out/logical0.json" 5 6 3 0 1 --suite logical
python -m benchmarks.compare_situ_register_gate "$out/layerreg0b.json" 5 6
python -m benchmarks.compare_situ_register_gate "$out/prod0b.json" 5 --logical
python -m benchmarks.compare_situ_register_gate "$out/tma0.json" 5 --logical --tma-control
python -m benchmarks.compare_situ_register_gate "$out/frozreg0.json" 4 --frozen
python -m benchmarks.compare_situ_register_gate "$out/frolog0.json" 4 1 --frozen --logical
python -m benchmarks.compare_situ_register_gate "$out/inf0.json" 4 2 --frozen --logical
python -m benchmarks.probe_situ_partner_tile "$out/gatefirst0.json" 5 --first-hit
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.compare_situ_register_gate "$out/layerlog1.json" 5 --logical
python -m benchmarks.compare_situ_register_gate "$out/tma1.json" 5 --logical --tma-control
python -m benchmarks.compare_situ_register_gate "$out/frozreg1b.json" 4 0 2 3 --frozen
python -m benchmarks.compare_situ_register_gate "$out/frolog1.json" 4 2 --frozen --logical
python -m benchmarks.probe_situ_partner_tile "$out/gatefirst1.json" 5 6 --first-hit
python -m benchmarks.report_situ_register_gate "$out"
```
