# SiTU expert inference on HOME

The [inference session](../inference.md#frozen-situ-experts) snapshots the
expert banks and independently copies the router. Only the dynamic source
keeps BF16 expert weights. A packed snapshot holds weights, scale grids and
two FP32 weight factors per bank. Dynamic activation scaling still runs
on every input. Training behavior and the default MoE backend are unchanged.

## Fixed-route comparison against MXFP8

[Paired samples and trial results](frozen.json) · [All percentiles](scorecard.csv) · [Kernel timings](frozen_nodes.json)

Both arms pack weights once, use SiTU and skip training saves. Both include
activation packing, expert GEMMs and FP32 weighted reduction on identical
assignments. Each gets two preliminary trials on the same GPU. MXFP8 compares
GLU vector widths 1 and 4. NVFP4 compares TMA and ping-pong using scatter
for full tiles and gather otherwise. The winners were width 4 and TMA.
These are warm fullgraph CUDA Graph replays. Each arm has 16 observations of
32 replays each in four order-balanced groups separated by four seconds.
The speedup uses the reciprocal median of group time ratios.

| Tokens | E × capacity | k | D | MXFP8 µs | NVFP4 µs | Speedup | Groups ≥1.35× |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 32 × 32 | 4 | 512 | 16.39 | 16.50 | 0.993× | 0/4 |
| 512 | 32 × 64 | 4 | 512 | 16.43 | 16.43 | 1.000× | 0/4 |
| 1,024 | 32 × 128 | 4 | 512 | 16.43 | 16.37 | 1.004× | 0/4 |
| 2,048 | 32 × 256 | 4 | 512 | 26.62 | 18.48 | 1.441× | 4/4 |
| 1,536 | 36 × 256 | 6 | 768 | 32.83 | 24.60 | 1.334× | 0/4 |
| 3,072 | 36 × 512 | 6 | 768 | 57.44 | 39.05 | 1.469× | 4/4 |

On these synthetic inputs, relative L2 to the FP32 calculation was
0.241–0.245 for NVFP4 and 0.065–0.066 for MXFP8. Exact agreement of packed
and dynamic outputs within a format does not establish trained model quality.

Separate CUDA traces on GPU 1 use 24 replays per shape and format. At 256
tokens the NVFP4 gate takes 6.56 µs and the down projection takes 2.62 µs.
MXFP8 takes 6.21 and 3.82 µs respectively. NVFP4 spends another 4.86 µs
in row maxima, factor reduction, quantization and gather versus 2.66 µs in
MXFP8 quantization and gather. Small capacities pad to 128 for NVFP4.
At 2,048 tokens the NVFP4 gate takes 5.50 µs versus 11.87 µs in MXFP8.
At 3,072 the corresponding times are 12.45 and 28.35 µs. The larger gains
come mainly from the gate. Individual trace medians exclude gaps and
need not sum to the paired measurement.

## Whole module with a shared expert

[Dynamic versus packed NVFP4](frozen_moe.json) uses identical weights,
native warp routing, a 512-wide shared SiTU expert, BF16 inputs and BF16
outputs. The router and shared schedule are fixed across arms. Dynamic NVFP4
uses its training layout. The packed arm tunes its two or four routed plans.
All four cases matched exactly in eager and compiled execution, including
replay after negating the input. This comparison measures the benefit of
preparation within NVFP4. It cannot establish a speedup over a full MXFP8 model.

| Tokens | GPU | Dynamic µs | Packed µs | Speedup | Packed first call |
|---:|---:|---:|---:|---:|---:|
| 256 | 0 | 216.41 | 201.99 | 1.072× | 9.98 s |
| 1,024 | 1 | 251.15 | 234.62 | 1.069× | 8.49 s |
| 2,048 | 0 | 311.62 | 293.51 | 1.062× | 8.22 s |
| 3,072 | 1 | 402.09 | 377.57 | 1.065× | 12.81 s |

The first call includes kernel compilation, router setup and expert tuning.
Snapshot construction took 1 ms to 1.14 s depending on compiler cache warmth.
The first call and snapshot construction are outside replay timings.

Count each persistent storage once since VirtualLayer exposes aliases.
E32 D512 goes from 14,225,416 to 4,050,968 bytes. E36 D768 goes from
23,695,880 to 6,738,456. The dynamic counts were corrected after timing
using the same model on CPU and the E32 count was cross-checked on CUDA.
These totals exclude transient buffers, graphs, cache and the original
model if the caller retains it. They are not peak VRAM.

## Row-scaled experts

The 307M and 1.005B training layouts use H256 row-scaled weights. Frozen
snapshots now support these and H128 row weights. Gate/up preparation
uses each expert's own halves and down preparation packs the flattened
rows. Only the forward payload and scale grids survive setup. Both
weight factors come from the original dynamic reduction. The router and
input equalization still operate on each new input. The 30-test GPU suite
covers H128 square, H128 row and H256 row weights, exact results on full
and padded assignments, compiled modules, shared aliases and fresh weights.

[H256 timings](frozen_row.json). Same two-candidate protocol as the H128
fixed-route controls, measured on GPU 1. Each count is the number of
tokens before top-four expansion. The benchmark excludes the router,
shared path and optimizer. All four groups per shape reached 1.35×.

| Tokens | E × C | D | MXFP8 µs | NVFP4 µs | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1,920 | 60 × 128 | 768 | 41.07 | 28.85 | 1.423× |
| 7,680 | 60 × 512 | 768 | 151.29 | 97.59 | 1.550× |
| 3,200 | 100 × 128 | 1024 | 96.20 | 49.86 | 1.928× |
| 12,800 | 100 × 512 | 1024 | 373.66 | 265.50 | 1.402× |

NVFP4 uses 45.5% less persistent expert storage than packed MXFP8.
Relative L2 to FP32 was 0.213–0.214 for NVFP4 and 0.0655–0.0656 for MXFP8.
This compares independently quantized operations on random inputs and
weights. See the [matched training study](matrix/README.md) for learned
quality with these expert widths.

## Reproduction

Use separate output files per GPU. The original study split expert indices
0, 2, 4 and 1, 3, 5. The full-module split was 0, 3 and 5, 2. The commands
below also work sequentially on one idle SM120 GPU.

```bash
python -m benchmarks.compare_frozen_situ "$out/frozen.json" 0 1 2 3 4 5
python -m benchmarks.compare_frozen_situ "$out/frozen_row.json" 6 8 7 9
python -m benchmarks.compare_frozen_situ "$out/frozen_nodes.json" 0 2 3 5 --nodes
python -m benchmarks.profile_frozen_moe "$out/frozen_moe.json" "$out/plan-cache" 0 2 3 5
python -m benchmarks.score_nvfp4_goal "$out"
```
