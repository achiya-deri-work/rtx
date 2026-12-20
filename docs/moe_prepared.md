# Prepared MoE experts and CUTLASS 4.9 on RTX 5090

20 December 2026 · PyTorch 2.15.0+cu132 · CuTe DSL 4.9 · SM120
· [API and constraints](moe_precision.md)
· [Timing samples and training histories](moe_prepared.json.gz)

Keep MXFP8 as the default. Retaining intermediate tensors accounts for
most of the training improvement on these two pools. For memory-sensitive
workloads, compare against the recomputing layer. For throughput, include
an MXFP8 saved-state baseline before deciding whether to use NVFP4.

## BalancedMoE

One pool, D768, E36, top-6, H128, no shared experts. Every row includes
the same tuned FP32 router configuration, both projections, activation
and combine. Training also includes all gradients. Fullgraph Inductor,
manual CUDA graph, static shapes, no optimizer or compilation in the timer.
Each cell is a median in microseconds. All rows start with the same
parameters, inputs and upstream gradient at each size.

| Routed experts | 3072 fwd | 3072 fwd + bwd | 9216 fwd | 9216 fwd + bwd |
|---|---:|---:|---:|---:|
| MXFP8 recompute | 408 | 920 | 1491 | 3080 |
| MXFP8 saved BF16 gate/up and output | 432 | 800 | 1532 | 2595 |
| Original grouped NVFP4 | 424 | 1008 | 1562 | 3560 |
| Prepared NVFP4, gather BF16 first | 441 | 810 | 1578 | 2640 |
| Prepared NVFP4, gather packed tokens | 411 | 793 | 1498 | 2537 |
| Same with 4-over-6 on the gate | 411 | 797 | 1503 | 2549 |

Prepared NVFP4 quantizes each X row once, then copies the selected
packed blocks and rearranges the scales for tensor-core loads. This saves
roughly 30 and 80 µs in forward versus gathering BF16 before quantization.
Backward prepares dY, its transpose and transposed X together. The SwiGLU
derivative packs both orientations while preparing the actual gated product
for down dW. Gradients use MXFP8 GEMMs. The weight on each route
differentiates against the actual BF16 expert output. Token dX accumulates
in FP32 before its BF16 store.

Against recompute, median paired training speedups are 1.159× and 1.214×.
Against saved MXFP8, the four group ratios are 1.005/1.008/1.008/1.008
and 1.021/1.023/1.023/1.023. The smaller difference is below a 2% screen.
No forward-only win over the faster MXFP8 row. These are whole-path
comparisons. Saved MXFP8 uses the legacy GLU needed to expose preactivations
and retains the product in MXFP8. NVFP4 retains it in BF16. The NVFP4
saves beyond inputs, weights and routing metadata cost
`2 × E × padded_capacity × (3H + D)` bytes, 40.5 and 121.5 MiB per layer
here. This is retained tensor storage, not a peak-memory measurement.

For one synthetic input per pool, changing the gate policy to 4-over-6
reduced relative L2 output error against recomputing MXFP8 from 24.47%
to 23.40% and 24.51% to 23.45%. Input gradient error fell from about
15.5% to 14.6%. Both policies used identical expert assignments.

## ConstrainedMoE

At 3072 tokens with 36 experts and 3–16 routes per token, mean 6,
capacity is 512. The fixed CUDA implementation runs all 64 repair rounds.
The adaptive implementation checks both degree bounds before entering
each conditional loop. The tied, random-projection and skewed probes
required 5, 1 and 5 rounds and matched the fixed assignments. The measured
replay required two rounds. Schedule alone took 19.846 versus 0.417 ms
(48.19× by paired groups, with some group variation). These timings exclude
transport, metadata, experts and backward.

For the complete compiled ConstrainedMoE forward and backward, D768,
H128, MXFP8 and no shared experts, the medians were **19.822 ms fixed
and 1.326 ms adaptive**. The paired estimate was 14.98×. Adaptive/fixed
group ratios were 0.0608, 0.0666, 0.0670 and 0.0668. Both arms had
timing variation. This comparison uses a separate input and compilation
from the isolated schedule. The layer output matched exactly, dX differed
by 0.1614% relative L2 and every parameter gradient by less than 0.0005%.
The size of the speedup depends on the number of rounds required.
The baseline here is the original fixed-budget ConstrainedMoE.

## FineWeb byte MLM

Two independent comparisons, each with seeds 841, 842 and 843. Each arm
trained an 18,761,862-parameter bidirectional encoder for 3072 updates
on 9,437,184 byte positions. The three D384 blocks use QK RMSNorm, RoPE,
six attention heads, E36 top-6 H128 plus one H256 shared expert. Each
3072-byte window is within one document, split into six independent
512-position attention segments with one routing pool. We used FP32 AdamW
masters, betas 0.9/0.95, peak learning rate 0.0005, matrix decay 0.1 and
gradient clip 1. The initial parameters and masked stream hashes match
within each seed. Validation used the same 48 windows with 22,111 masked
targets from a separate suffix. An earlier 768-step absolute-position pilot
stalled near 15% accuracy. All rows below use the revised recipe.

| Run | Experts and router | Bits per masked byte | Accuracy | Paired Δ bits | Bits with common MXFP8 evaluation |
|---|---|---:|---:|---:|---:|
| A | MXFP8 + FP32 | 1.54965 | 68.82% | — | 1.54965 |
| A | MXFP8 + BF16 projection to FP32 | 1.53816 | 69.00% | −0.01149 | 1.53831 |
| A | NVFP4 + FP32 | 1.55745 | 68.80% | +0.00781 | 1.55650 |
| B | MXFP8 + FP32 | 1.54376 | 68.93% | — | 1.54376 |
| B | NVFP4 gate 4-over-6 + FP32 | 1.54609 | 69.00% | +0.00233 | 1.54459 |
| B | NVFP4 + BF16 projection to FP32 | 1.54692 | 69.04% | +0.00316 | 1.54579 |

The common evaluation loads each trained parameter set into the MXFP8
expert and FP32 router graph. All arms learned. The repeated baseline
shifted 0.00589 bits between runs despite matched inputs. The paired
4-over-6 deltas were +0.01718, −0.01154 and +0.00134. Three seeds cannot
establish equivalence or a reliable advantage from the scale policy.
This study covers BalancedMoE and a short training horizon.

## CUTLASS 4.9 grouped operators

The [4.9 operator example](https://github.com/NVIDIA/cutlass/blob/v4.9.0/operators/examples/010_moe_grouped_gemm.ipynb)
uses `IndexPtrGroupedGemmArguments`. We queried the tagged source's
operator package (0.4.0) on both projections. Without an architecture
filter, discovery returned 81 BF16, 90 MXFP8 and 180 NVFP4 operators per
projection. `target_sm="120a"` returned zero in all six cases. Explicit
SM100a discovery returned the same counts as unfiltered discovery. MXFP8
weight gradients with K offsets returned 0 and 90 respectively. No SM100
code was launched.

The [native SM120 grouped interface](https://github.com/NVIDIA/cutlass/blob/v4.9.0/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu)
can run on this GPU. The benchmark instantiates the grouped universal
adapter with BF16 output, FP32 accumulation, a 128×128×128 tile,
cooperative or ping-pong scheduling and both M and N raster orders.
RTX uses its existing prepared ping-pong kernels. Both consume the same
packed operands and swizzled scales with unit outer factors. dX and dW
measure the corresponding prepacked shapes. Each timed graph excludes
quantization, pointer construction, workspace initialization and routing.
Pointers stay fixed for replay. The table compares RTX to the fastest of
four native schedules per shape, in µs. Each entry is RTX / CUTLASS.

| Format | Projection | Phase | Capacity 512 | Capacity 1536 |
|---|---|---|---:|---:|
| MXFP8 | gate | forward | 13.23 / 18.18 | 34.25 / 42.32 |
| MXFP8 | gate | dx | 14.59 / 21.57 | 66.00 / 71.90 |
| MXFP8 | gate | dw | 13.31 / 19.68 | 33.30 / 40.38 |
| MXFP8 | down | forward | 11.01 / 18.94 | 54.04 / 63.91 |
| MXFP8 | down | dx | 7.94 / 11.52 | 18.59 / 24.61 |
| MXFP8 | down | dw | 8.96 / 14.59 | 21.50 / 27.54 |
| NVFP4 | gate | forward | 11.52 / 13.31 | 19.39 / 26.58 |
| NVFP4 | down | forward | 10.90 / 17.92 | 52.35 / 56.94 |

All four native schedules produced zero relative L2 error versus RTX for
every tested shape. RTX was 1.09–1.72× faster than the best native
schedule for each shape. Equal capacities let RTX use a regular grouped
layout. This trial says little about heterogeneous groups or other GPUs.

## Reproduction

Use an idle SM120 device. Both the layer and GEMM comparisons use
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four-second gaps.
B visits all alternatives in alternating order across groups. Each arm
has 16 samples, averaging 16 layer calls or 64 GEMM calls per sample.
The constrained comparisons use two calls per sample and require
`paired_bench.py` from the GPU benchmarking skill on PYTHONPATH.
Training requires the local FineWeb uint16 byte corpus.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.moe_precision matched1.json --prepared --tokens 3072
python -m benchmarks.moe_precision matched9.json --prepared --tokens 9216
python -m benchmarks.train_moe_precision trainp2.json --val-batches 48
python -m benchmarks.train_moe_precision trainp3.json --val-batches 48 --arms base nvfp4_46 nvfp4_mixed
export PYTHONPATH="$HOME/.codex/skills/gpu-benchmarking/scripts:${PYTHONPATH:-}"
python -m benchmarks.constrained_repair adbench.json
python -m benchmarks.constrained_repair adlayer.json --layer
```

Only the standalone operator experiment requires a local v4.9.0
CUTLASS checkout and nvcc. Set CUTLASS to the checkout root.

```bash
for fmt in nv mx; do
  flags=()
  if [ "$fmt" = mx ]; then flags+=(-DRTX_TRIAL_MXFP8); fi
  nvcc -arch=sm_120a -std=c++17 --expt-relaxed-constexpr -O3 -Xcompiler=-fPIC -shared \
    -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" "${flags[@]}" \
    benchmarks/cutlass49_grouped.cu -o "grouped_$fmt.so"
  python -m benchmarks.cutlass49_grouped "$CUTLASS" "grouped_$fmt.so" "g$fmt.json"
done
```
