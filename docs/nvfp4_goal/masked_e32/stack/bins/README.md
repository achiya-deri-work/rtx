# E32 quota repair and masked gradients at 8,192 tokens

**The combined change saved 0.14–0.16 ms per NVFP4 update.** Both routing and shared SiTU improvements held up in reverse order. Routing also accelerated MXFP8. With both formats on the faster router, the 1.25× target still requires another 0.54–0.55 ms with AdamW or 0.93 ms with Muon.

| Optimizer and run | MXFP8 ms, old → bins | NVFP4 ms, old → bins → bins + SiTU | NVFP4 gain | Matched ratio, old → new |
|---|---:|---:|---:|---:|
| AdamW [first](ebins0.json) | 9.947 → 9.815 | 8.552 → 8.420 → 8.394 | 1.81% | 1.164× → 1.170× |
| AdamW [reversed](ebconfirm0.json) | 9.932 → 9.816 | 8.544 → 8.425 → 8.399 | 1.69% | 1.164× → 1.169× |
| Muon [first](ebins1.json) | 11.527 → 11.433 | 10.218 → 10.097 → 10.080 | 1.41% | 1.126× → 1.135× |
| Muon [reversed](ebconfirm1.json) | 11.549 → 11.421 | 10.225 → 10.115 → 10.070 | 1.52% | 1.127× → 1.132× |

The 2,048-key bin schedule won 16 of 16 groups in each format. Doubling capacity to 4,096 keys on NVFP4 cost 0.05–0.12% in the initial comparison. The smaller schedule also uses half the additional scratch. The shared SiTU change gained another 0.22–0.41% over the new router alone, winning 16 of 16 groups. Keep it as an experimental schedule.

## Inverse RoPE experiment

The two-choice fused QKV path reproduced the training histories. Incremental throughput over the combined change varied by board and optimizer. Both tile choices won all four AdamW groups and lost all four Muon groups. The scorecard uses the combined change without rotary fusion.

| Threads per QK block | AdamW backward ms | AdamW update gain | Muon backward ms | Muon update gain |
|---|---:|---:|---:|---:|
| Separate packing | 4.077 | — | 3.959 | — |
| 128 | 4.066 | +0.131% | 3.951 | −0.043% |
| 256 | 4.073 | +0.016% | 3.951 | −0.104% |

## What changed

The [quota selector](../../../../../rtx/_routing_hard.py) now selects [direct bins](../../../../../rtx/kernels/routing_quota_cached.py) for the segmented 32-expert, top-four, 8,192-token schedule with 256 threads, four cached keys per thread and exact early exit. The same factory supplies the compile-ahead job. The router defaults and solver are unchanged. Both formats use per-sample Sinkhorn and pooled QB and repair.

Each expert gets space for 2,048 proposals. The extra key storage is 32 × 2,048 × 8 bytes, or 512 KiB per workspace. Fixed offsets remove two prefix sums and allow insertion during proposal counting. Target selection also applies accepted moves. Overflowing bins can rescan proposals into the 32,768-key tail. Source and destination passes have separate cursors and reuse the same storage. Selection still ranks the full FP32 priority key with original position breaking ties.

The [shared SiTU change](../../../masked_dense/refresh/zero_guard/README.md) keeps signed zero on the corrected reciprocal path in the shared derivative and gradient packer. Routed experts already used the corrected derivative. The QKV experiment folds inverse RoPE, QK RMSNorm backward and both gradient orientations together. It keeps FP32 rotation and the BF16 rounding points, the two-choice 4/6 fit on Q/K input gradients, and the original V and weight-gradient encodings. Q/K affine gradients retain their eight-row reduction order.

## Graph profile

[Nsight Systems measurements](profile.csv) cover [updates 13–24](ebtrace0.json) of the AdamW NVFP4 encoder on GPU 0. Both paths executed the same number of repair rounds at each update, averaging 26.08. The new graph used the registered quota dispatch. Mean times split overlapping intervals equally between active kernels. Use the unprofiled measurements above for throughput.

| Mean per update | Prior | Direct bins and shared SiTU |
|---|---:|---:|
| Quota launches | 260.8 | 130.4 |
| Quota kernels | 446.2 µs | 338.1 µs |
| Shared and routed SiTU derivatives | 255.7 µs | 237.7 µs |
| Shared incoming gradient packing | 59.8 µs | 53.2 µs |
| Gaps between graph kernels | 673.7 µs | 647.9 µs |
| Total graph span | 8.651 ms | 8.502 ms |

## Scope and checks

The six-block D512 encoder has 32 routed H128 experts, top four, H512 shared SiTU, 16 × 512 masked-byte inputs, QK RMSNorm and BF16 attention. We kept the previous [input reuse and overlap schedules](../saves/README.md). AdamW on GPU 0 also uses the paired gate stores in both branches. Muon on GPU 1 keeps the prior gate. The board and optimizer are paired, so compare within each row.

Each arm ran 12 warmups and 16 windows of 32 complete updates. Every pair followed ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps, or the reverse order. Setup, pauses and validation are outside timing. Ratios use the reciprocal median of the four group time ratios. [Window percentiles, phase times and setup allocations](updates.csv) include incremental peak allocation, which depends on allocator reuse. The phase columns are median event samples at the ends of the windows.

All comparisons use seed 741. The runs verify all 524 loss, accuracy and gradient norm readings against each format’s archive. At steps 12, 140, 268, 396 and 524 the variants within a format also compare validation, optimizer state and RNG exactly. These checks preserve the existing learning difference between formats.

The 29 targeted routing and compile-ahead tests passed. They include CUDA Graph replay with four simultaneous source and destination overflows, tied priorities, signed zero and reversion to balanced inputs. Four rotary tests checked packed codes, scales, outer factors, partners and affine partials byte for byte, including zero gradients.

## Reproduction

Use the [same data and environment](../../per_sample/protocol.md) on the two HOME RTX 5090s. Use a new output directory on every run. The original timing harness forced both strides during capture. The current harness uses the registered path for 2,048 and explicitly forces the historical control and 4,096 alternatives. The Nsight trace runs separately from timing.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
b=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    python -P -m benchmarks.compare_e32_bins "$i" "$b/ebins$i.json" --other 4096
    python -P -m benchmarks.compare_e32_bins "$i" "$b/ebconfirm$i.json" --reverse --tiles 1 2
done
export CUDA_VISIBLE_DEVICES=0
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$b/ebtrace0" python -P -m benchmarks.trace_e32_saves 0 "$b/ebtrace0.json" nv guard
python -P -m benchmarks.report_e32_bins "$b" "$b/updates.csv" ebins ebconfirm --profile "$b/ebtrace0.sqlite"
python -P -m pytest -q tests/test_e32_quota_bins.py tests/test_e32_rotary.py tests/test_routing_quota_cached.py tests/test_sparse_sequence_kernels.py::test_direct_quota_bins tests/test_sparse_stack_kernels.py::test_fused_repair_exact_with_changing_quotas tests/test_compile_ahead.py::test_shared_quota_factory_tracks_packed_and_direct_abi
```
