# Frozen SiTU experts with 17–48 slots

The frozen H128 autotuner can now try a 16-row kernel at two or three stripes per expert. At E128 and 32 slots the routed layer is **1.39–1.46× faster than the best of the three prior NVFP4 plans** on the two HOME RTX 5090s. It reaches 1.55–1.61× packed MXFP8. Smaller expert counts see less benefit. E36 still trails MXFP8 on both cards.

## Full prefill on trained models

The new plan improved token-to-logits throughput **4.04–4.16%** against the prior frozen NVFP4 path. The smallest gain in any group was 3.57%. Each checkpoint uses a four-block 165.6M-parameter causal decoder, E128 top four, D768, H128 and a shared expert. Two 512-token sequences form one routing pool. The checkpoint labels identify the original training optimizer. No optimizer runs during inference.

| Checkpoint and GPU | Prior → new p50 µs | New p95 / p99 µs | vs prior | vs packed MXFP8 | vs BF16 | NVFP4 / MXFP8 loss | NVFP4 / MXFP8 accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| [AdamW, GPU 0](prefstriptiming0.json) | 1,373 → 1,318 | 1,490 / 1,491 | 1.040× | 1.136× | 1.219× | 0.638303 / 0.636547 | 79.827% / 79.893% |
| [Muon, GPU 1](prefstriptiming1.json) | 1,567 → 1,502 | 1,692 / 1,693 | 1.042× | 1.067× | 1.158× | 0.594774 / 0.592077 | 81.140% / 81.217% |

The [driver](../../../benchmarks/prefill_situ_stripes.py) restored the [original 3,000-step snapshots](../trained_inference/transfer/prefill/e128/protocol.md) and checked model, data and device fingerprints. Only the routed search space changed between NVFP4 arms. Each selected the same shared expert plan and input reuse in all four blocks. The previous search chose the register gate and the expanded search chose the striped gate. Every packed MXFP8 expert plan matched its dynamic reference on the first layer at fixed assignments. Each format uses the same router configuration, tied head and BF16 attention core. Projection, routed and shared weights are prepacked in the two low-precision formats.

Both NVFP4 arms matched eager and compiled first-batch hashes and full validation loss and accuracy on 524,288 targets per checkpoint. Packed MXFP8 remained more accurate on both. These are single-seed checkpoints and the comparison measures prefill, excluding incremental decoding, host transfer and sampling.

The [first GPU 0](prefstripcold0.json) and [first GPU 1](prefstripcold1.json) processes started with fresh tuning journals. New processes recovered the same plans and eager hashes without adding trials. Conversion, first calls, warm calls and compilation are recorded separately. First-call times share caches across arms within a process and depend on arm order. They are excluded from throughput. Each pair used the four-group order below with 16 observations per arm, each averaging 16 compiled graph replays. Percentiles use the prior NVFP4 pair. Tail estimates have only 16 samples.

## Fixed assignments

Pairs in the table give GPU 0 / GPU 1. Times are medians from the comparison with prior NVFP4. Speedups are medians of four within-group latency ratios. Capacity is the number of slots per expert. All inputs are local.

| E × capacity | D, k | Tokens | Prior µs | Striped µs | vs prior | vs MXFP8 | Weakest vs MXFP8 |
|---|---|---:|---:|---:|---:|---:|---:|
| 128 × 32 | 768, 4 | 1,024 | 38.91 / 36.87 | 26.65 / 26.48 | 1.460 / 1.392 | 1.613 / 1.551 | 1.611 / 1.545 |
| 128 × 48 | 768, 4 | 1,536 | 39.32 / 38.91 | 34.94 / 34.82 | 1.124 / 1.118 | 1.446 / 1.404 | 1.442 / 1.402 |
| 32 × 32 | 512, 4 | 256 | 16.44 / 16.43 | 14.38 / 14.36 | 1.145 / 1.144 | 1.139 / 1.060 | 1.137 / 1.058 |
| 32 × 48 | 512, 4 | 384 | 18.34 / 16.42 | 16.38 / 14.38 | 1.119 / 1.142 | 1.003 / 1.140 | 1.002 / 1.140 |
| 36 × 32 | 768, 6 | 192 | 22.54 / 20.54 | 21.00 / 20.52 | 1.073 / 1.001 | 0.977 / 0.909 | 0.974 / 0.906 |
| 64 × 32 | 1024, 8 | 256 | 26.63 / 25.52 | 24.63 / 24.59 | 1.081 / 1.036 | 1.165 / 1.133 | 1.163 / 1.129 |

[GPU 0](stripes0.json) · [GPU 1](stripes1.json) · [Measurement code](../../../benchmarks/compare_situ_stripes.py) · [Tests](../../../tests/test_situ_short_bank.py)

The comparison includes activation packing, the routed gate/up and down products, SiTU, and FP32 weighted combine. It excludes routing, shared experts and the rest of the model. All arms use prepacked weights. The MXFP8 control uses MXFP8 for both products. Eight alternating screening observations per candidate selected the faster of two MXFP8 schedules and the fastest prior NVFP4 plan. The candidate was fixed before these comparisons. Independent first-hit searches selected it in all 12 cases and read it back without new journal entries. Tuning took 1.51–4.56 seconds and same-process lookup took 0.97–1.13 ms. This is a small grid on one GPU family.

On three new inputs with changed activations and combine weights, every NVFP4 schedule reproduced the original TMA result exactly. The random inputs test arithmetic, not model quality. Each held-out group uses 32 fullgraph CUDA Graph replays per observation. We used ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps, reversing labels, comparison order and graph construction on GPU 1. E36 on GPU 1 was effectively tied against prior NVFP4. Timing differences of a few tenths of a percent should be treated as noise.

## Implementation

The [kernel](../../../rtx/kernels/situ_short_bank.py) maps a work index to an expert and a 16-row stripe. Four gate warps cover all 256 columns for one stripe. Only its live rows read the assignment table. Native scale addresses still use a 128-row grid, so the same packed weights and activation scale layout work with the old and new plans. The down projection and final reduction use a compact stride rounded to 16 rows. For E128 D768 at capacity 32, the BF16 down buffer shrinks from 24 MiB to 6 MiB. This describes one temporary.

The [candidate list](../../../rtx/_frozen_situ.py) keeps TMA first and retains the register and ping-pong alternatives. Single-stripe pools retain both existing short schedules. At 17–48 slots only the fully unrolled four-warp gate enters the search. At 64 slots the exploratory comparison showed no reliable improvement, so larger pools keep their previous candidates. The [cache key](../../../rtx/autotune/frozen_situ.py) changes only where the search expanded. Training and optimizer behavior are unchanged.

## Reproduce

Use the HOME Torch 2.15.0+cu132 and CuTe DSL 4.9 environment with the repository on PYTHONPATH.

```bash
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_stripes "$out/stripes0.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_stripes "$out/stripes1.json" --reverse
```


For the full-model test, use the original snapshot files, set `work` to their directory, and run the following on each card with `i` set to 0 or 1.

```bash
export CUDA_VISIBLE_DEVICES="$i" OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
opt=adamw
if [ "$i" = 1 ]; then opt=muon; fi
python -m benchmarks.prefill_situ_stripes "$opt" "$work/$opt.pt" "$out/cache$i" "$out/prefstripcold$i.json"
python -m benchmarks.prefill_situ_stripes "$opt" "$work/$opt.pt" "$out/cache$i" "$out/prefstriptiming$i.json" --reload "$out/prefstripcold$i.json"
```
