# Dense SiTU training saves and backward scratch

Use the paired BF16 stores as a candidate for training. Retain full-sized hidden scratch for the throughput comparison. The two-panel option reduces peak allocation and has mixed effects on throughput. No optimizer, scale recipe or activation precision changed.

## Complete bidirectional updates at 8,192 tokens

The [phase and allocation table](updates.csv) includes the original NVFP4 one-grid schedule (`x4`), true MXFP8 and the alternatives. Each row below compares matched wall-time groups. Phase times are the median of 16 single-update event samples. The ratios use 16 windows of 32 complete updates, including clipping, optimizer and metric readback. Warmup, compilation, validation and the three four-second gaps are excluded. Pairwise ratios are computed independently, so their medians need not multiply exactly.

| Model and order | x4 vs MXFP8 | Paired stores vs MXFP8 | Gain over x4 | Wins vs x4 | Forward ms, x4 → paired |
|---|---:|---:|---:|---:|---:|
| D512 AdamW [screen](save0.json) | 1.30498× | 1.30974× | 0.354% | 4/4 | 1.160 → 1.141 |
| D512 AdamW [reversed](qualified0.json) | 1.30656× | 1.31064× | 0.296% | 4/4 | 1.159 → 1.142 |
| D512 Muon [first](muon1.json) | 1.21969× | 1.22207× | 0.195% | 4/4 | 1.111 → 1.098 |
| D512 Muon [reversed](muon_again1.json) | 1.21969× | 1.22416× | 0.315% | 4/4 | 1.111 → 1.090 |
| D1024 Muon [screen](save1.json) | 1.26639× | 1.26944× | 0.277% | 4/4 | 3.442 → 3.406 |
| D1024 Muon [reversed](qualified1.json) | 1.26762× | 1.26752× | 0.012% | 3/4 | 3.458 → 3.410 |

Paired saves won 23 of 24 groups against x4. These windows share one seed and are correlated. The D1024 gain weakened in reverse order. Muon still needs about 0.39–0.40 ms at D512 and 0.59–0.63 ms at D1024 to sustain 1.30×.

The two rows marked screen use the gate implementation directly, with two different shared-memory layouts. Their reversed runs use the registered schedule and compare it with the same gate plus half-sized scratch. Both D512 Muon runs use the registered gate alone. Both orders use seed 741 and the existing 16 × 512 masked-byte data, QK RMSNorm, FP32 RoPE and BF16 attention. All 524 loss, accuracy and gradient norm readings matched each precision's archive. NVFP4 validation, RNG and optimizer states matched its control at steps 12, 140, 268, 396 and 524. This preserves the existing fixed-token learning gap. The new schedules have single-seed evidence. The [three-seed qualification](../pack_grid/README.md) applies to x4.

## What changed

The [gate epilogue](../../../../../rtx/kernels/situ_eden.py) retains the 8×8 BF16 gate/up pair layout. Each lane owns words four columns apart. Neighboring lanes exchange the inner two words and issue one contiguous 64-bit store per lane. The FP32 SiTU activation still reads the original accumulators. Only the copies saved for backward round to BF16. The selected layout uses the high two column bits to permute the shared banks. The two gates feed the same backward.

[Isolated D512](gate0.json) measured 50.70 → 47.17 µs and [D1024](gate1.json) measured 135.15 → 131.48 µs with 16 MMA warps, three stages and four-way K unrolling. Each test compared the saved BF16 payload, packed FP4 codes and scales byte for byte after three changes of input. The screen used 12 randomized windows of 16 graph replays. [E32](expert0.json) and [E128](e1280.json) with 1,024 rows per H128 expert measured 22.76 → 22.51 and 122.59 → 120.81 µs. These are isolated gate results. Expert schedules remain unchanged.

The [dense tuner](../../../../../rtx/autotune/situ_eden.py) exposes `gate_path="pairs"` and `adjoint_path="paired_half"` independently. Paired saves require 16 MMA warps. Changing to eight warps restores the TMA gate. The half-scratch proposal requires at least 8,192 rows with two equal 128-row-aligned panels. An explicit plan with incomplete panels or misaligned saved pairs keeps the full allocation. The public defaults are unchanged.

Both [D512](tune512.json) and [D1024](tune1024.json) revision 19 searches selected paired saves, x4 and full scratch. All 32 trials per width passed, and both warm lookups required zero trials. D512 also selected four-way split-K down dW. The training replay retained the archived unsplit reduction order to isolate the change. The [earlier search](search0.json) included two panels before the paired gate was available.

## Why keep a split backward

[Nsight Systems](profile.csv) measured updates 13–24 on [D512](before0.json) and [D1024](before1.json). The gate cost 277 and 934 µs per update. Computing dHidden and applying the derivative cost 439 and 1,216 µs together. Fusing them would avoid writing and reading 480 MiB and 1,280 MiB of FP32 intermediates per update. Those are logical bytes, which include accesses that can hit L2.

The [D512](local0.json) and [D1024](local1.json) fully fused 64×64 kernels passed the four bytewise operand comparisons on normal, zeroed and changed inputs. Both transforms, signs and scale corrections stay in the CTA. The fastest fused schedules took 92.03 and 199.96 µs versus 72.90 and 154.98 µs for separate kernels. [Warp-local exchange](warp0.json) took 102.18 µs at D512. These variants stay in the benchmark. The measurements do not establish the hardware cause of the slowdown.

[Split D512](split0.json) favored the original full grid. [Split D1024](split1.json) favored 4,096-row panels. The panels reuse a 40 MiB FP32 buffer in place of 80 MiB, preserving the full token stride of the transposed dW operand. The complete D1024 effect was +0.154% [first](paired1.json) and −0.107% [reversed](reverse1.json). A separate cooperative dHidden kernel gained 0.148% and 0.014% respectively. The [registered two-panel path](native1.json) reduced incremental training peak from 3,027.3 to 2,987.3 MiB at +0.053% throughput. These are allocator peaks during model setup and graph warmup in the paired process. Resident state did not shrink by 40 MiB. [D512](adamw0.json) lost 0.216% with panels alone.

## Reproduce

Use the pinned [HOME setup](../../../masked_e128/protocol.md). Run from the repository root with the package on PYTHONPATH. Use GPU 0 for D512 AdamW and GPU 1 for both Muon models. The example uses D1024 on GPU 1. Use a fresh directory for each run.

```bash
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -P -m benchmarks.probe_situ_local 1024 "$out/split1.json"
python -P -m benchmarks.probe_situ_local 1024 "$out/local1.json" local_128_3_1 loop_128_3_1 local_128_2_2 local_128_4_1 local_256_2_1
python -P -m benchmarks.probe_situ_save_pairs 1024 "$out/gate1.json"
python -P -m benchmarks.compare_situ_local 1024 muon "$out/save1.json" save4 save3
python -P -m benchmarks.compare_situ_local 1024 muon "$out/qualified1.json" pairs combined --reverse
python -P -m benchmarks.report_situ_local "$out" "$out"
```

Run the two D512 Muon orders on GPU 1 with `python -P -m benchmarks.compare_situ_local 512 muon "$out/muon1.json" pairs` and `python -P -m benchmarks.compare_situ_local 512 muon "$out/muon_again1.json" pairs --reverse`. Use a new report directory to avoid overwriting earlier results.

For the search, run `python -P -m benchmarks.probe_dense_adjoint 1024 "$out/tune1024.json" --tune` on GPU 0. For the profiler, capture `benchmarks.trace_dense_pack` with Nsight Systems CUDA profiler API capture, graph node tracing and SQLite export. Pass both before0.sqlite and before1.sqlite in the source directory to the report with `--profile`.
