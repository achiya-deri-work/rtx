# E32 gate scheduling and optimizer preparation

[Fused E32 input-gradient scaling](floor/README.md) saved one launch and improved backward in 32/32 groups over the previous NVFP4 schedule. Backward reached 1.408–1.434× full MXFP8 at 8K and 1.160–1.182× at 4K. Complete isolated AdamW updates improved by 0.46–0.62% on average. The earlier measurements below use separate row scaling.

**At 8,192 tokens the routed SiTU layer passed 1.35× full MXFP8 in each direction on both RTX 5090s.** Across the two planned runs and an extra construction-order check, the weakest of 24 paired groups reached 1.435× forward and 1.377× backward. At 4,096 tokens backward still needs about 11.7–11.8 µs less time.

This is one D512 layer with 32 H128 experts, top four, fixed balanced routes, FP32 incoming gradient and AdamW. The MXFP8 implementation uses MXFP8 for all six products. No router or shared branch is timed. This leaves the model measurements and the dynamic packing scorecard unchanged.

## Directional qualification

All ratios compare throughput. Each cell uses the median of four paired group ratios. Backward times are pooled medians in µs for the [previous optimizer-packed NVFP4 schedule](../README.md) and the new one. The last column compares complete isolated updates with clipping and optimizer writeback.

| Tokens | GPU | Run | Backward µs, old → new | F / MX | B / MX | F+B / MX | Update / MX | Update / old NVFP4 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | Primary | 77.70 → 75.97 | 1.450× | 1.140× | 1.247× | 1.104× | 1.010× |
| 4,096 | 1 | Primary | 75.67 → 73.89 | 1.418× | 1.139× | 1.239× | 1.100× | 1.006× |
| 8,192 | 0 | Primary | 134.74 → 130.07 | 1.453× | 1.385× | 1.408× | 1.205× | 0.992× |
| 8,192 | 1 | Primary | 131.29 → 125.93 | 1.438× | 1.413× | 1.421× | 1.230× | 1.019× |
| 8,192 | 0 | Repeat | 134.72 → 130.29 | 1.450× | 1.383× | 1.407× | 1.205× | 0.991× |
| 8,192 | 1 | Repeat | 131.41 → 125.87 | 1.441× | 1.416× | 1.425× | 1.231× | 1.020× |
| 8,192 | 0 | Reversed build | 135.07 → 129.30 | 1.449× | 1.392× | 1.410× | 1.221× | 1.018× |
| 8,192 | 1 | Reversed build | 130.90 → 126.23 | 1.448× | 1.410× | 1.424× | 1.213× | 0.991× |

[Protocol](protocol.md) · [Group ratios and p50, p95 and p99](timing.csv) · [Selection screens](screens.csv)

## What changed

The optimizer already supplies the weights for the forward and input-gradient GEMMs. The weight gradient still consumes the current activations and output gradient. Its randomized Hadamard transform runs across expert slots. The MS-EDEN factors depend on live gradients. See the [operand map](../../../../README.md#what-stays-in-backward) and [shared expert check](../../../../banks/shared_rht/README.md).

We tried splitting the rounding and input transform, then varying the order of the last two products, the token reduction, the CTA limit and the store pipeline. The selected schedule keeps the combined operand preparation. It starts dX on the main stream with at most 128 CTAs and a two-way swizzle, then overlaps gate/up dW with both dX and the token sum. The K128 dW kernel uses four epilogue stages, three mainloop stages at 8K and two at 4K. Both gradients finish before the graph returns. Only the benchmark uses this rewrite.

| GPU at 8K | dX µs | Token sum µs | Gate/up dW µs | Combined span µs | Backward span µs |
|---:|---:|---:|---:|---:|---:|
| 0 | 14.14 → 17.47 | 6.51 → 8.54 | 10.21 → 25.54 | 31.07 → 26.11 | 134.01 → 128.83 |
| 1 | 13.31 → 16.51 | 6.91 → 7.95 | 9.66 → 24.26 | 30.11 → 24.61 | 130.43 → 124.80 |

All three kernels ran longer individually. Their [actual overlapping intervals](overlap.csv) saved about 5 µs. Each trace uses 26 profiled replays after four warmups. The speed ratios above use separate unprofiled runs.

## Why the update result changed sign

At 8K we reversed graph construction while keeping timing order fixed. In one order the new schedule lost about 0.9% per update and in the other it gained about 1.85% on either card. Giving the two orders equal weight by geometric mean yields 4.06% and 3.98% faster backward, and just 0.51% and 0.45% faster updates. The repeat checked reproducibility and gets no extra weight here.

| GPU | Built first | Torch norm µs, old → new | AdamW weight kernels µs, old → new | Publication µs, old → new |
|---:|---|---:|---:|---:|
| 0 | Old | 7.33 → 11.78 | 87.26 → 90.21 | 5.54 → 5.47 |
| 0 | New | 10.85 → 7.89 | 87.81 → 90.13 | 5.50 → 5.54 |
| 1 | Old | 7.09 → 11.84 | 87.04 → 89.97 | 5.38 → 5.31 |
| 1 | New | 10.83 → 7.68 | 87.70 → 90.29 | 5.36 → 5.38 |

The slow norm followed construction order. The weight kernels also took 2.3–3.0 µs longer after the new backward. Scale publication was nearly unchanged. In a [separate control](clipping.csv) we kept both sets of gradients fixed and identical, crossed each with both optimizer states and swept 256 MiB before each isolated update. The norm took about 20 µs for all four combinations. All four produced byte-identical state and norm after 30 updates. Rows with a slash identify optimizer state / gradient source. These controls implicate the preceding work and allocation order. They cannot identify a particular cache set or physical mapping.

## Optimizer preparation with the same backward in every arm

We rechecked both [AdamW writers](../../../../banks/e32/README.md) against fresh NVFP4 with this new gate schedule throughout. The per-bank writer publishes each bank's peak in its own kernel. The grouped writer publishes both together. Both fit the forward and dX orientations while writing the updated weights.

| Tokens | GPU | Per-bank F / fresh | Per-bank B / fresh | Per-bank update / fresh | Grouped update / fresh | Faster update groups per writer |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | 1.232× | 0.995× | 1.0218× | 1.0262× | 12/12 |
| 4,096 | 1 | 1.243× | 0.984× | 1.0168× | 1.0182× | 12/12 |
| 8,192 | 0 | 1.153× | 1.001× | 1.0253× | 1.0401× | 12/12 |
| 8,192 | 1 | 1.162× | 0.997× | 1.0119× | 1.0110× | 8/12 |

[Balanced results](balanced.csv) give equal weight to three construction orders, using the geometric mean of the three median group ratios. Each implementation occupied each slot once per GPU and size, after the separate reference. Reversing the original order alone leaves the per-bank writer in the middle. That additional diagnostic is in [all timings](packing.csv) with `mirror=True` and excluded from the balanced aggregate. Groups in one process share their allocations.

Both writers won 44/48 complete update groups. All four misses for each writer occurred when that writer occupied the first timed construction slot on GPU 1 at 8K. Both writers improved forward plus backward in all 48 groups. The largest gain comes from skipping weight preparation in forward. Fresh packing already supplies the saved layout before backward. The grouped writer's advantage over per-bank ranged from −0.09% to +1.45% across the four cases. Keep both available to a full-update tuner. This evidence does not support a universal winner for the isolated layer.

### Numerical controls

Each schedule passed the FP32 screen for the output and four gradients. The initial screens draw random signs in build order. With seeds matched explicitly, the two backward schedules agreed exactly for three changed inputs, gradients and routes, including RNG advancement and optimizer state. Timed groups also checked final state equality, finiteness and range flags. The writer comparison checks both delayed implementations against a separate encoder and compares them exactly at group endpoints. Fresh packing uses current peak / 1536. Both writers use previous peak / 768. Fresh and delayed trajectories can differ. The short checks establish implementation agreement under the same policy. See [independent E128 training](../../../../holdout/README.md) for learning evidence.

### Reproduction

From the repository root with Torch 2.15.0+cu132, CuTe DSL 4.9 and CUDA Toolkit 13.2 on idle HOME GPUs. The selection screens record 12 randomized six-update means after four warmups. The timed comparisons use the alternating groups and four-second gaps in the [protocol](protocol.md). Each group has four observations per arm, each averaging six updates. The 256 MiB sweep before each forward is outside the clock. The qualification driver uses the Torch 2.15 seed rewrite and requires the audited SM120 setup.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
export CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH MAX_JOBS=2
out=$(mktemp -d)
export TORCH_EXTENSIONS_DIR="$out/extensions"
for gpu in 0 1; do
  export CUDA_VISIBLE_DEVICES="$gpu"
  rev=()
  opp=(--reverse)
  if ((gpu)); then rev=(--reverse); opp=(); fi
  idx=$((5*gpu))
  screen=(python -P -m benchmarks.screen_situ_e32_tail)
  "${screen[@]}" "$out/split$gpu.json" "$idx" "${rev[@]}"
  "${screen[@]}" "$out/join2$gpu.json" "$idx" "${rev[@]}" --keys joint:{x,w,row,weight,first,mid,last}_{0_128,-16_256}
  "${screen[@]}" "$out/cross$gpu.json" 0 "${rev[@]}" --keys joint:x_0_128/{freefull256,s256low,full256,s256}/{wide128,free,wide,swide}
  "${screen[@]}" "$out/small$gpu.json" 5 "${rev[@]}" --keys joint:{x,w,row,weight}_0_128/s256low/{wide,swide,wide128,short}
  for name in pair repeat floor trace; do
    mode=()
    if [[ $name == floor ]]; then mode=(--small); fi
    if [[ $name == trace ]]; then mode=(--trace); fi
    python -P -m benchmarks.compare_situ_e32_tail "$out/$name$gpu.json" "${rev[@]}" "${mode[@]}"
  done
  python -P -m benchmarks.compare_situ_e32_tail_order "$out/mirror$gpu.json" "${rev[@]}"
  python -P -m benchmarks.probe_situ_e32_tail_clip "$out/clip$gpu.json" "${rev[@]}"
  python -P -m benchmarks.probe_situ_e32_tail_clip "$out/revclip$gpu.json" "${opp[@]}"
  python -P -m benchmarks.compare_situ_e32_tail_pack "$out" "${rev[@]}"
  python -P -m benchmarks.compare_situ_e32_tail_pack "$out" "${rev[@]}" --mirror
  for n in 1 2; do
    python -P -m benchmarks.compare_situ_e32_tail_rotate "$out" "$n" "${rev[@]}"
  done
done
CUDA_VISIBLE_DEVICES='' python -P -m benchmarks.report_situ_e32_tail --root "$out"
```

To audit the archived data alone, run `python -P -m benchmarks.report_situ_e32_tail` from the repository root. The report verifies source fingerprints for the paired runs and the timing orders. The exploratory screens include shapes, versions and checks without source hashes.
