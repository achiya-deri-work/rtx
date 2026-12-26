# D512 O projection at 4K with register loads

**Keep the cooperative TMA schedule.** The best register variants tied its forward kernel span on GPU 0 but lost the independent eight-call comparison on both cards. The experiment leaves the public and experimental tuners unchanged.

## Design

The [CuTe prototype](../../../../../../benchmarks/probe_projection_registers.py) changes where the existing 4/6 encoder writes each packed word. Each 16×64 panel holds 32 contiguous 16-byte fragments. Lane `4i+t` gets rows `i` and `i+8` at K offsets `8t` and `8t+32`. The four words supply one A fragment or two B fragments for the existing SM120 block-scaled MMA. The warp streams K64 panels directly from global memory to registers without a shared-memory ring. Neighboring warps request some of the same fragments again. The kernel applies the original 2⁻¹⁷ multiplier before the BF16 store.

The packer can permute W rows to let each lane write four or eight consecutive BF16 values. Another layout interleaves adjacent panels' scale words for wider loads. The forward launches still pack both operands from current BF16 inputs. Backward retains the BF16 sources, uses cooperative dX, 64×64 dW, dW-first scheduling and the original stochastic rounding. Tests compare output, dX, dW and RNG byte for byte against the TMA control on seeds 711–714. This confirms equivalence to the NVFP4 control for those draws. It does not resolve the [precision gap](../../../../masked_penalty.md).

## Performance

[GPU 0](oregreplay0.json) and [GPU 1](oregreplay1.json) measured separate compiled forward and backward graphs with genuine dynamic MXFP8 plan 1. Each cell gives GPU 0 / GPU 1. All 32 forward groups missed 1.35×. All 32 backward groups cleared 1.20×. The backward code is identical across NVFP4 arms, so those timing differences cannot be credited to the forward change.

| NVFP4 arm | Forward µs | F / MX | B / MX | Joint / MX |
|---|---:|---:|---:|---:|
| Cooperative TMA | 8.212 / 7.720 | 1.233 / 1.285 | 1.423 / 1.509 | 1.373 / 1.444 |
| Four-value stores | 8.227 / 7.801 | 1.247 / 1.271 | 1.445 / 1.524 | 1.392 / 1.444 |
| Eight-value stores | 8.267 / 7.789 | 1.204 / 1.272 | 1.407 / 1.527 | 1.356 / 1.451 |
| Eight-value stores and paired scales | 8.141 / 7.800 | 1.244 / 1.269 | 1.407 / 1.528 | 1.367 / 1.465 |

### Is the replay boundary responsible?

One more comparison uses the same two-stage TMA control and the paired-scale challenger with distinct input, weight, output and gradient storage for each projection. All calls run serially, each with fresh packs. Depth eight amortizes graph replay overhead and changes the working set. It cannot isolate a single cause. The two independent trials of paired scales versus TMA lost on both [GPU 0](oregdepth0.json) and [GPU 1](oregdepth1.json) at depth eight. The second run also measures TMA directly against MXFP8.

| GPU | Independent calls | MXFP8 → TMA forward µs/call | TMA F / MX | Range across groups | TMA B / MX | TMA joint / MX |
|---|---:|---:|---:|---:|---:|---:|
| [0](oregcontrol0.json) | 1 | 9.973 → 8.124 | 1.261 | 1.206–1.290 | 1.402 | 1.367 |
| 0 | 8 | 9.557 → 7.113 | 1.344 | 1.342–1.347 | 1.670 | 1.588 |
| [1](oregcontrol1.json) | 1 | 9.899 → 7.676 | 1.300 | 1.250–1.320 | 1.503 | 1.450 |
| 1 | 8 | 9.254 → 6.971 | 1.328 | 1.325–1.330 | 1.659 | 1.576 |

None of the eight-call TMA groups reached 1.35× forward. This does narrow the eight-call shortfall to roughly 0.03 and 0.12 µs/call at the observed medians. Keep the single-call target open separately. The single-call gap is about 0.74 and 0.34 µs. Avoid using a back-to-back projection benchmark to predict complete training speed.

[All paired results](timing.csv) include per-call medians and p95/p99 of the 16 twelve-replay averages. Ratios use reciprocal medians of the four within-group candidate/control time ratios. Each pair uses ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second pauses and the reverse assignment on GPU 1.

## What limits this approach

Nsight Systems recorded 64 replays per graph on [GPU 0](trace0.csv) and [GPU 1](trace1.csv). Times below are median microseconds. The dependent GEMM starts before packing completes and waits before reading either operand. Its kernel duration includes that wait. The span measures first start to last completion. Between-replay gaps are excluded from the span.

| Schedule | Pack | Overlap | Span | Between replays | GEMM registers/thread | Dynamic shared memory |
|---|---:|---:|---:|---:|---:|---:|
| MXFP8 | 2.080 / 1.984 | −0.176 / −0.288 | 8.224 / 7.984 | 2.016 / 2.272 | 95 | 101,376 B |
| NVFP4 TMA | 2.080 / 1.952 | 0.576 / 0.544 | 5.824 / 5.568 | 2.368 / 2.624 | 168 | 54,288 B |
| Four-value stores | 2.208 / 2.112 | 0.800 / 0.736 | 5.824 / 5.632 | 2.368 / 2.560 | 102 | 0 B |
| Eight-value stores | 2.240 / 2.176 | 0.128 / 0.128 | 5.824 / 5.568 | 2.368 / 2.624 | 100 | 0 B |
| Paired scales | 2.240 / 2.176 | 0.800 / 0.768 | 5.824 / 5.664 | 2.368 / 2.560 | 98 | 0 B |

Moving operand reads into registers saved shared memory and reduced register count, but the new packing layout cost 0.128–0.224 µs more. The traced span by itself favors NVFP4 TMA by 1.41–1.43×. That metric excludes inter-replay time and does not qualify the forward target.

## Search and reproduction

Each GPU screened 300 candidate entries across four rounds with two TMA controls per round. Several candidates repeat. Each screen checks six changing inputs and times 24 observations in randomized order after four warmups. Each observation averages 16 replays of eight calls on reusable buffers. Use the compiled comparisons above for speed claims.

| Screen | Entries per board | Best register schedule µs | Controls µs, faster stripe |
|---|---:|---:|---:|
| Initial, two-value stores on [0](orega0.json) and four on [1](orega1.json) | 24 | 6.928 / 6.144 | 6.144 / 5.888 |
| [Warp geometry](oregnear0.json) and [raster order](oregnear1.json) | 72 | 6.279 / 5.911 | 6.144 / 5.888 |
| [Output width](oregstore0.json) and [pack stores](oregstore1.json) | 108 | 6.175 / 5.904 | 6.144 / 5.888 |
| [Panel data](oregld0.json) and [scale vectorization](oregld1.json) | 96 | 6.238 / 5.984 | 6.144 / 5.902 |

The first six fields in each register key are warp tile M and N in units of 16, CTA warps, K unroll, permuted W and stripe. Optional fields are eight-value output, rearranged pack stores, pack warps and panel grouping. Bit 0 pairs data and bit 1 pairs scales. Both boards favored 16 warps covering four rows and four columns of 32×32 warp tiles.

The final probe includes the paired-panel load options added in the last screen. The earlier three screens used the same logical layouts with the original per-panel load loop. Compiler instruction order can differ. The compiled comparisons use the final code.

Use the [study environment](../../../../masked_e128/protocol.md), an empty output directory and idle SM120 boards. The two depth comparisons share the original [depth harness](../../../../../../benchmarks/compare_projection_replay_depth.py). The control run adds a direct MXFP8 versus TMA pairing.

```bash
set -e
b=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES=$i
    rev=()
    vec=()
    if ((i)); then rev=(--reverse); vec=(--vector); fi
    for phase in a near store ld; do
        case "$phase" in
            a) args=("${vec[@]}") ;;
            near) args=(--local) ;;
            store) args=(--store) ;;
            ld) args=(--group) ;;
        esac
        python -P -m benchmarks.probe_projection_registers "$b/oreg$phase$i.json" "${args[@]}"
    done
    python -P -m benchmarks.compare_projection_registers "$b/oregreplay$i.json" "${rev[@]}"
    python -P -m benchmarks.compare_projection_registers "$b/oregdepth$i.json" --depth "${rev[@]}"
    python -P -m benchmarks.compare_projection_registers "$b/oregcontrol$i.json" --depth --compare-control "${rev[@]}"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$b/oregtrace$i" \
        python -P -m benchmarks.compare_projection_registers "$b/oregtrace$i.json" --trace "${rev[@]}"
    python -P -m benchmarks.report_projection_forward "$b/oregtrace$i.json" "$b/oregtrace$i.sqlite" > "$b/trace$i.csv"
done
python -P -m benchmarks.report_projection_registers --root "$b"
```

Run `python -P -m benchmarks.report_projection_registers` to check the archived groups and regenerate the timing table without a GPU.
