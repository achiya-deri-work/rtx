# H128 weight-gradient tiles

The new CuTe kernel packs 64 expert slots per tile for the two weight gradients. Across the five previously slow shapes and one repeat, **backward improved 0.9–2.3%** against the previous NVFP4 tiles. All 24 independent backward timing groups favored the new tiles. The complete forward and backward improved 0.5–1.6%. No additional shape cleared the two 1.35× gates against MXFP8.

## Independent layer measurements

Each timing pair compares a fixed registered schedule against its original 128-slot version on the same card. Only the X and Z tiles change. The last two columns use a separate pair against full MXFP8. The unit is µs for old and new backward times. S means 64 slots × 32 channels with 128 threads, W means 64 × 64 with 256 threads.

| Tokens | E / k / D | GPU | X / Z | Old → new B | B speedup | F+B speedup | F vs MX | B vs MX |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 4096 | 32 / 4 / 512 | 0 | S / S | 92.29 → 90.14 | 1.023 | 1.014 | 0.957 | 0.959 |
| 4096 | 32 / 4 / 512 | 1 | S / S | 88.29 → 86.33 | 1.023 | 1.016 | 0.958 | 0.962 |
| 8192 | 32 / 4 / 512 | 0 | W / S | 156.17 → 153.66 | 1.016 | 1.012 | 1.161 | 1.165 |
| 7680 | 36 / 6 / 768 | 1 | W / W | 254.98 → 252.93 | 1.009 | 1.005 | 1.283 | 1.645 |
| 4096 | 64 / 8 / 1024 | 0 | W / W | 251.07 → 245.69 | 1.021 | 1.009 | 1.085 | 1.747 |
| 8192 | 128 / 4 / 768 | 1 | W / S | 234.30 → 231.64 | 1.017 | 1.008 | 0.986 | 1.885 |

[All measurements including p50/p95/p99](layers.csv) · [Fixed GPU 0](reg_tile0.json) · [Fixed GPU 1](reg_tile1.json) · [Coverage across families](../coverage.csv)

The controls use the same dynamic weight scans, square 16×16 blocks, two-way 4/6 selection, RHT16, paired wide derivative, grouped scatter and hidden route gradient. MXFP8 computes all six products in MXFP8 and saves BF16 gate/up and the expert output. NVFP4 handles all six in NVFP4 with stochastic MS-EDEN derivatives. Each comparison includes both orientations of both weights, input scatter, both projections, activation, combine and all four gradients on fixed balanced assignments. Optimizer, router and shared experts are outside this measurement. See the separate [optimizer and cache study](../publish/README.md).

## What changed

The [new kernel](../../../rtx/kernels/situ_partner_tile.py) reads sixteen adjacent FP4 values per lane with one common scale. Each lane decodes a full block, applies the random sign and optional route weight, and stores FP32 values in shared memory. An XOR of the slot and channel bits spreads stores and transposed loads over the shared banks. Four adjacent lanes each own one 16-slot transform and write consecutive packed groups. Random draws, scale rounding, the 4/6 error comparison and both contraction axes stay the same. The old and new paths allocate identical outputs. The new transpose uses 8 or 16 KiB of shared scratch per CTA, with no additional saved activations.

The [experimental schedule](../../../rtx/experimental_situ_moe.py) accepts `64x32x128` and `64x64x256` for `x_tile` and `z_tile` on the H128 square-weight path. The three numbers give slots, channels and threads. Existing two-number choices retain their meaning. Unaligned inputs and single-expert packs use the original transpose. Paths that need only one of the two gradients retain the original tile when they bypass the paired pack. Existing models keep their original explicit configurations. Only the square-weight [tuning space](../../../rtx/autotune/situ_experts.py) advances to version 17.

## Profiling

Median summed times for both dW operand packs, then the complete backward span, in µs on GPU 0. The profiler measures twelve replays per phase. Timing gates above use independent unprofiled comparisons.

| E × slots | Both packs before → after | Backward before → after |
|---|---:|---:|
| 32 × 512 | 15.74 → 13.90 | 91.78 → 90.10 |
| 32 × 1024 | 27.68 → 24.58 | 157.89 → 154.43 |
| 36 × 1280 | 55.15 → 53.10 | 266.14 → 263.97 |
| 64 × 512 | 47.34 → 43.84 | 250.19 → 245.71 |
| 128 × 256 | 41.71 → 37.23 | 243.46 → 238.24 |

[Kernel timings](partner_trace.json) · [Profiled plans and FP32 checks](partner_trace_plans.json)

E32 at 4K still needs about 26 µs less backward time, more than the entire cost of the two remaining packs. The incoming gradient cast, token-axis gather and rotation, and packed row gather take 6.9, 8.9 and 3.5 µs. The hidden derivative adds 10.5 µs. At 8K those four kernels take 15.7, 17.3, 6.4 and 21.2 µs. Reducing the number of times the incoming gradient is read and materialized is the next opportunity.

## Screening and validation

Two HOME 5090s, SM120, Torch 2.15.0+cu132 and CuTe DSL 4.9. The raw JSON file suffix identifies the GPU for the two-card trials. Isolated screens inform candidate selection only.

1. [Dual pack screen](../../../benchmarks/probe_situ_pack_tiles.py) tested 12 exact forward and transposed weight layouts. The changes included byte permutation, CTA height, cache hints, and forward, reverse and square traversal. [GPU 0](tiles0.json) · [GPU 1](tiles1.json). Six configurations were screened in complete graphs on each case in [the first pass](tile_layer0.json) and [the second pass](tile_layer1.json). Choose the fastest challenger by forward and then compare with the baseline. Reversing traversal and using byte permutation helped E128 forward by 2.1% on GPU 0. E36 improved 0.7–1.0% forward. This did not justify changing the training kernel. The variants remain in the benchmark.
2. The [row cast screen](../../../benchmarks/probe_situ_cast_row.py) passed exact checks for the BF16 copy, E2M1 payload and intermediate scales on both boards, including tiny inputs. [GPU 0](row_probe0.json) · [GPU 1](row_probe1.json). The [full-graph follow-up](row_layer0.json) changed E32 backward by −0.06% and +0.27% at 4K and 8K after the partner change. These wider loads also remain in the benchmark.
3. The [partner screen](../../../benchmarks/probe_situ_partner_tile.py) compared both packs on each of five shapes and checked all six outputs against byte references using three seeds, poisoned buffers, mixed signs, zeros and changing payloads and scales. [GPU 0](partner0.json) · [GPU 1](partner1.json). Complete layer screens compared four X/Z combinations against the reference. [GPU 0](partner_layer0.json) · [GPU 1](partner_layer1.json). The 64-channel, 128-thread candidate did not win any complete case and stays outside the tuning axes. The fixed tests above use the registered schedule strings and the default gate unroll. They include a second measurement of E32 at 4K. They supersede the earlier probes for coverage.
4. All full-graph screens use a synthetic FP32 oracle. For three new seeds changing inputs, both weight banks and upstream gradients, changing the operand pack alone leaves output, dX, both dW, routing-weight gradient and RNG state unchanged. [Tests](../../../tests/test_situ_partner_tile.py) cover unaligned capacities, reverse ordering, partial gradients, fullgraph, eligibility, first-hit evaluation and cache hits. No new convergence claim follows from a timing result.

Each comparison uses four timing groups in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps. Each of 16 samples per arm averages 12 complete passes. Speedup is the reciprocal median of the four candidate/control median time ratios. The two controls run separately. In the CSV, first and second tile refer to gate/up and down weight packs for the tile screen, X and Z for backward and first-hit, and values per lane and wide-load flag for the row experiment.

## First-hit search

The [initial search](partner_first.json) already offered the new 64-slot tiles. The [revised search](partner_reseed.json) also tries them together with the wide paired derivative, packed gather and a shape-dependent panel width. It uses one of the same eight trials. The tuner chose 64-slot tiles on three of five shapes initially and all five after the change. On GPU 1 all 80 trials completed successfully. Searches took 10.5–14.0 seconds per shape. Each immediate second call hit the cache and the CUDA RNG state was unchanged.

The table gives speedups of the revised selections over the initial selections in fresh fullgraph replays. The last two columns compare against the previously screened MXFP8 schedule. MXFP8 did not run a new eight-trial search, so this comparison does not replace the fixed coverage measurements above.

| Tokens | Experts | Replay GPU | Forward | Backward | F+B | F vs MX | B vs MX |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 32 | 1 | 1.001 | 1.042 | 1.027 | 1.019 | 0.956 |
| 8192 | 32 | 1 | 0.976 | 1.043 | 1.019 | 1.124 | 1.240 |
| 7680 | 36 | 0 | 1.004 | 1.007 | 1.006 | 1.285 | 1.607 |
| 4096 | 64 | 1 | 1.011 | 1.021 | 1.017 | 1.098 | 1.785 |
| 8192 | 128 | 0 | 1.064 | 1.026 | 1.043 | 0.979 | 1.821 |

All 20 combined timing groups favored the revised selections. E36 gained less than 1%. E32 at 8192 traded forward performance for a faster training pass, so this search is unsuitable for choosing an inference schedule. Across three additional seeds per case, both NVFP4 selections produced identical output and routing-weight gradients, zero measured relative L2 difference for all other gradients and identical post-replay CUDA RNG state. Each trial changed inputs, both weight banks, assignments and upstream gradients. [GPU 0 replays](winners0.json) · [GPU 1 replays](winners1.json)

## Reproduction

Run from the repository root on idle GPUs. Use a fresh output directory for each run. The `--before-joint` flag reconstructs the initial candidate list by omitting the new joint seed. The original initial search ran before this seed was added. Both historical modes omit the later dY candidates.

```bash
out=$(mktemp -d)
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_pack_tiles "$out/tiles0.json" 3 1 6 5
python -m benchmarks.compare_situ_pack_tiles "$out/tile_layer0.json" 1 3 5
python -m benchmarks.probe_situ_cast_row "$out/row_probe0.json"
python -m benchmarks.probe_situ_partner_tile "$out/partner0.json" 5 0 1 6 3
python -m benchmarks.compare_situ_pack_tiles "$out/partner_layer0.json" 5 1 3 --partner
python -m benchmarks.compare_situ_pack_tiles "$out/reg_tile0.json" 0 6 5 --registered
python -m benchmarks.compare_situ_pack_tiles "$out/row_layer0.json" 5 0 --row
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
    -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/trace" \
    python -m benchmarks.profile_situ_h128 "$out/partner_trace_plans.json" --partner 5 0 1 6 3
python -m benchmarks.report_situ_mx "$out/trace.sqlite" "$out/partner_trace.json"
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.probe_situ_pack_tiles "$out/tiles1.json" 1 3 5 6
python -m benchmarks.compare_situ_pack_tiles "$out/tile_layer1.json" 6 0 1
python -m benchmarks.probe_situ_cast_row "$out/row_probe1.json"
python -m benchmarks.probe_situ_partner_tile "$out/partner1.json" 0 5 6 1 3
python -m benchmarks.compare_situ_pack_tiles "$out/partner_layer1.json" 0 6 5 --partner
python -m benchmarks.compare_situ_pack_tiles "$out/reg_tile1.json" 1 3 5 --registered
python -m benchmarks.probe_situ_partner_tile "$out/partner_first.json" 5 0 1 6 3 --before-joint
python -m benchmarks.probe_situ_partner_tile "$out/partner_reseed.json" 5 0 1 6 3 --before-dy
python -m benchmarks.compare_situ_pack_winners "$out/winners1.json" 6 5 0 --root "$out"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_pack_winners "$out/winners0.json" 3 1 --root "$out"
python -m benchmarks.report_situ_pack_tiles "$out"
```
