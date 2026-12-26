# D512 O at 4K with private K stages and wider packing

**Keep the [registered warp store](../warp_out/README.md).** Across both HOME RTX 5090s the new packing schedules changed single-call forward by −0.79% and +0.33% against it. No single-call forward group cleared 1.35× against dynamic MXFP8. Every backward group cleared 1.20×.

[Paired medians and tails](paired.csv) · [Screen rankings](screens.csv) · [Packed data and output checks](codes0.json) · [GPU 0 pairs](paired0.json) · [GPU 1 pairs](paired1.json)

## Paired forward and backward

Times include packing fresh BF16 X and W. Both NVFP4 schedules save BF16 references and use identical dW-first 64×64 and cooperative dX kernels. The MXFP8 control uses dynamic plan 1. Every forward has a backward. Eight-call graphs use eight distinct sets of tensors.

| GPU | Calls | Selected F / MX | B / MX | F+B / MX | F groups ≥1.35× | Registered F / MX | Selected F / registered |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1.259× | 1.410× | 1.375× | 0/4 | 1.298× | 0.992× |
| 1 | 1 | 1.316× | 1.500× | 1.449× | 0/4 | 1.315× | 1.003× |
| 0 | 8 | 1.375× | 1.673× | 1.601× | 4/4 | 1.363× | 1.003× |
| 1 | 8 | 1.350× | 1.674× | 1.594× | 2/4 | 1.354× | 1.001× |

Each column uses an independent direct pairing. Speed is the reciprocal median of four candidate-to-control latency ratios. Groups followed ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps, reversing labels and capture order on GPU 1. Each sample contains 12 successive training replays. The tables report 16 sample means per arm including p50, p95 and p99. The 1.350× result on GPU 1 is marginal.

## What the search tested

The earlier [trace](../warp_out/nodes.csv) measured a 5.2–5.4 µs pack-to-output interval and a 2.8–2.9 µs gap before the next forward graph. Two separate changes tested whether reducing waits or packing overhead would shorten the whole operation.

- [Private stages](../../../../../../benchmarks/probe_projection_static.py) give each of four K128 panels its own 18 KiB shared storage and transaction barrier. The regular warp store would have needed 106,528 bytes total. Two rotating 16×16 panels per warp bring this below the 101,376-byte limit. One, two or four math warps or dedicated warps issue TMA, with one or two N tiles per stripe. Against the registered two-stage control all 12 variants lost at depth eight on each card. The fastest private variant took 7.226 vs 6.969 µs on GPU 0 and 7.063 vs 6.835 µs on GPU 1. The best depth-one differences were under 1.1% in the screen. This tests the combined storage and scheduling change.
- [Native packing](../../../../../../benchmarks/probe_projection_lane16.py) compares 33 plans. Each lane handles 8 or 16 values with 4 to 32 warps per block. A full K16 can use a 256-bit read or two 128-bit reads in row or scale order. Two eight-value errors accumulate separately before the same final FP32 comparison. The 4/6 arithmetic, native BF16 residual and output store match the incumbent. The winner at one call used K16 in scale order on both boards. At eight calls GPU 0 preferred K8 with six warps and GPU 1 preferred K16 with four warps. The independent pairs above give too little evidence to expand the runtime portfolio.

Both searches compiled the full training graphs and checked changed inputs, bitwise BF16 outputs, dX, dW and random stream advancement. Training screens retained 16 randomized samples per plan after four rounds of warmup. Paired validation used fresh inputs and the full training comparisons selected independently at each depth. A separate GPU 0 check compared packed payloads, scales, outer factors and outputs for six input scales. These are isolated projections. Whole-update speed is tracked [separately](../../../../bidi_active.csv).

## Reproduction

Use the HOME Torch 2.15 cu132, CuTe DSL 4.9 environment in the repository root with a fresh output directory. Select only an idle board. The last command rebuilds the tables after both boards have finished.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
export CUDA_VISIBLE_DEVICES="$i"
rev=()
if [ "$i" = 1 ]; then rev=(--reverse); fi
python -P -m benchmarks.probe_projection_static "$out/static$i.json" "${rev[@]}"
if [ "$i" = 0 ]; then
  python -P -m benchmarks.probe_projection_lane16 "$out/codes0.json" --kernels
fi
python -P -m benchmarks.probe_projection_lane16 "$out/lanes$i.json" "${rev[@]}"
python -P -m benchmarks.probe_projection_lane16 "$out/paired$i.json" --screen "$out/lanes$i.json" "${rev[@]}"
python -P -m benchmarks.report_projection_static --root "$out"
```
