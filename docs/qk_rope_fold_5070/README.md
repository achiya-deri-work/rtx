# Q prologue coefficient reuse on the RTX 5070 Laptop

This experiment times one Q forward from contiguous BF16 `[tokens, heads, width]` inputs. It includes RMSNorm, both learned affine halves, query log-gain, split-half RoPE, the selected output format, and the FP32 inverse RMS write for training. The gain and RMSNorm weights are FP32. Each token has its own sine/cosine row, shared across heads.

| Arm in timings.csv | Work timed on every call |
|---|---|
| `baseline` | Build `exp(log_gain[h]) * weight[d]` in a single small kernel, then run the branch's forward kernel. |
| `direct` | Combine inverse RMS and head gain in the consumer, apply the two affine weights to the normalized activations, then rotate. |
| `fold` | Build the four RoPE–affine coefficients on chip per position and head tile. Broadcast them across the tile's heads. Apply head gain with inverse RMS. |
| `shared` | Build a four-coefficient FP32 table per position, then apply it across all heads. Apply each head's gain with inverse RMS. |
| `per_head` | Build a four-coefficient FP32 table per position **and** head with the gain included, then apply it. |
| `shared_cached`, `per_head_cached` | Apply the corresponding already-built table with the selected consumer schedule. These columns assume valid coefficients on entry. |

For weights `w0` and `w1` on paired channels and half-width frequencies `s` and `c`, the four coefficients are `c*w0, s*w1, s*w0, c*w1`. In the shared case a position consumes `8 × width` bytes of table storage, independent of head count. Including head gain in storage multiplies the table size by the number of heads. A change to positions, frequencies, or affine weights invalidates both tables. Changing a query head's gain also invalidates its per-head table. Reusing a position table across examples with identical positions is an additional possibility outside this sweep.

## Results

Across 144 configurations the direct formulation achieved a geometric mean 1.157× baseline speed and the on-chip fold achieved 1.156×. Direct gain fusion reached 1.343× at 512 tokens, 1.177× at 4,096, 1.097× at 8,192 and 1.032× at 32,768. Materializing coefficients with the build included had zero fastest medians.

Each cell below gives latency relative to direct fusion. Smaller is faster. Each row is the geometric mean of 12 cases, covering 8,192 and 32,768 tokens, three head widths and both output formats.

| Heads | Fold on chip | Shared table, build + apply | Shared table, apply only | Per-head table, build + apply |
|---:|---:|---:|---:|---:|
| 1 | 1.017× | 3.753× | 1.773× | 3.749× |
| 4 | 0.999× | 1.834× | 1.179× | 6.947× |
| 8 | 1.004× | 1.624× | 1.155× | 7.573× |
| 16 | 1.001× | 1.228× | 1.049× | 7.327× |
| 32 | 1.001× | 1.132× | 1.047× | 6.127× |
| 64 | 0.997× | 1.062× | 1.015× | 5.276× |

At a fixed 524,288 token/head rows and width 128, the BF16 shared table cost 1,036.5 µs for 32,768 × 16, and 853.3 µs for 8,192 × 64. Direct fusion cost 843.0 and 806.3 µs respectively. More heads per position amortize the preparation and decrease the number of distinct position rows.

At 32,768 tokens, 64 heads and width 128 the shared FP32 table occupies 32 MiB. Baking the gain into all head-specific coefficients requires 2 GiB. The BF16 forward took 3.405 ms with direct gain fusion, 3.413 ms with on-chip folding, 3.617 ms with the shared table and 15.997 ms with the per-head table. MXFP8 took 2.398, 2.401, 2.601 and 14.277 ms respectively.

The independent repeat at 512 × 16 × 64 favored the on-chip fold over direct by 1.037× for BF16 and 1.061× for MXFP8. The 1.055× BF16 fold advantage at 32,768 × 64 × 32 fell to 1.002× on repeat. These results support offering the two on-chip variants to the forward autotuner and keeping table materialization out of the training-forward search on this GPU.

## Measurement

The matrix crosses 512, 4,096, 8,192 and 32,768 tokens with 1, 4, 8, 16, 32 and 64 heads, widths 32, 64 and 128, and BF16 or MXFP8 output. All paths use FP32 intermediate arithmetic with FP fusion disabled. Every measured schedule must pass a sampled FP32 forward oracle covering all heads and including the first and final token. The oracle checks inverse RMS and MXFP8 block scale codes.

The baseline searches 10 row/warp configurations. The low-head sweep includes token tiles up to 64 to give it comparable coverage at one head. Each alternative searches 10 to 30 token-tile, head-tile and warp configurations depending on head count. Each table builder also searches five configurations. Three randomized screening rounds select two finalists per arm. Three more rounds select each arm's schedule. Nine fresh randomized rounds compare the selected schedules. CUDA events time repeated CUDA graph launches with preallocated buffers. JIT compilation, tuning, allocation and input generation are outside the timed range. The same buffers are reused, so small footprints can be cache-resident.

[All medians and table sizes](timings.csv) · [Raw final timings, selected schedules and numerical errors](samples.jsonl.gz) · [Independent repeats](rechecks.jsonl.gz) · [Benchmark source](../../benchmarks/bench_qk_rope_fold.py)

To reproduce from the repository root on the Torch 2.15.0+cu132 environment with Triton 3.9.0, run

```bash
PYTHONPATH=. python benchmarks/bench_qk_rope_fold.py \
  --tokens 8192 32768 512 4096 --heads 4 16 64 1 32 8 --widths 64 128 32 \
  --out results.jsonl
```

`clear_winner` in the CSV requires a median speedup of at least 1.03× against the next-fastest arm with building included, and a win in at least seven of the nine corresponding rounds. The timings measure the Q prologue forward only. K, backpropagation and end-to-end attention are outside this measurement.

The final matrix uses a complete second pass for heads 1, 4 and 8 after widening their token tiles. For heads 16, 32 and 64 the search space stayed the same and the original measurements were retained. Independent repeats used seed 11683 and reran the schedule selection in a fresh process.
