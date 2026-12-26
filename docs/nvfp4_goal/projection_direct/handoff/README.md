# D512 output projection with a dependent GEMM launch

**At 4,096 tokens the new schedule improved compiled forward by 10.6–16.1% and the forward plus backward pass by 3.6–3.7% over the selected Direct control.** Both 5090s still miss the 1.35× forward target. All eight backward groups passed 1.20×. The [experimental tuner](../../../../rtx/autotune/eden_projection.py) can try the schedule. Public defaults and optimizer settings are unchanged.

[Follow-up on unrolling, store buffers and packing](turn/README.md) found no consistent joint improvement over this schedule.

## Compiled qualification

The two operands enter in BF16. Each call packs rows from current values and retains the original BF16 tensors. Backward prepares columns during stochastic gradient-scale rounding. Both MXFP8 and NVFP4 pay for preparation. These are isolated output projections, without attention, optimizer or model training overhead.

| HOME 5090 | MXFP8 F / B µs | NVFP4 F / B µs | F / B / joint vs MXFP8 | Weakest F / B | Joint vs Direct |
|---|---:|---:|---:|---:|---:|
| [0](confirm0.json) | 9.948 / 34.744 | 7.948 / 24.840 | 1.259 / 1.400 / 1.359 | 1.171 / 1.368 | 1.037 |
| [1](confirm1.json) | 10.028 / 33.519 | 8.065 / 22.551 | 1.238 / 1.471 / 1.410 | 1.217 / 1.424 | 1.036 |

Each of three arms screened four plans twice, choosing by joint time. Both cards selected MXFP8 plan 1, Direct with wide stores, and handoff with four stages. All selected plans kept the same backward schedule throughout measurement. Each sample averages 12 CUDA Graph replays, with 16 samples per arm in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order and four seconds between groups. GPU 1 reversed graph construction and comparison order. Latencies are pooled medians and speedups use within-group ratios. Forward still needs to save 0.58–0.64 µs at the median. [Group ranges and percentiles](../../scorecard.csv) · [Coverage](../../coverage.csv)

The [first registered run on GPU 0](reg0.json) and [GPU 1](reg1.json) selected plain Direct instead. Joint throughput improved 3.2–3.3%. The [prototype on GPU 0](held0.json) and [GPU 1](held1.json) used the same backward. The confirmation above records per-candidate correctness seeds and shape for the scorecard.

## What changed

* The [packer](../../../../rtx/kernels/eden_projection.py) uses eight warps per block and 16-byte BF16 loads. Two lanes fit each group of 16 elements. The fixed outer factors allow an exact power-of-two bias adjustment and a corrected reciprocal for the two 4/6 candidates. The loss comparison and tie order stay the same.
* The packer issues an early programmatic dependent launch trigger. The [GEMM](../../../../rtx/kernels/pingpong.py) initializes its shared-memory pipeline and waits for packing before any operand or factor read. Each block owns one 128×128 tile. Eight math warps in a 4×2 arrangement share three or four K128 input stages and two 64×64 BF16 store slots. The 128 blocks fit in one wave on the 170-SM 5090.
* The [operator](../../../../rtx/experimental_direct_projection.py) keeps producer and consumer adjacent on the caller stream. The tuner exposes handoff_3 and handoff_4 to aligned SM120 K512 problems with at most one output tile per SM and BF16 saves. Only these tuning contexts move to revision 5. The eager training tuner chose the existing wide-store plan on [GPU 0](tune0.json) and [GPU 1](tune1.json). Eager and compiled selection remain distinct.

## Isolating the launch effect

In the [Nsight Systems trace](timeline.csv) of the four-warp pack, the serial pack took 2.048 µs, the gap 0.192 µs and the GEMM 4.256 µs at the median. An early trigger reduced the reported gap to 0.001 µs, with 2.143 µs packing and 4.320 µs GEMM. The trace does not establish concurrent execution. The serial gap between independent graph replays was 1.696 µs. The trace covers 32 replays per variant. A [single-copy screen](hand0.json) was sensitive to replay overhead. The [16-copy screen](series1.json) on the other card suggested testing the eight-warp early trigger.

The [replay-depth experiment](../../../../benchmarks/compare_projection_replay_depth.py) fixes both NVFP4 arms at eight pack warps, four input stages and the same cooperative GEMM. It changes the trigger and corresponding wait. With eight independent calls per graph, each with fresh packing of distinct tensors, early launch improved forward by 2.8% on [GPU 0](depth0.json) and 5.1% on [GPU 1](depth1.json). Joint gains were under 1%. With one call per graph the change was mixed. The larger improvement over Direct includes the pack arithmetic and cooperative GEMM. Eight calls reached 1.241–1.254× MXFP8 forward. Changing the replay boundary alone did not close the gap.

## Checks and reproduction

The [tests](../../../../tests/test_projection_handoff.py) compare payload and scale bytes across every nonnegative finite BF16 peak with both signs represented across the two operands. They also cover unaligned pointers, multiple output widths, opcheck, fullgraph replay, invalid geometry, retention and tuner cache hits. Each compiled candidate matched Direct on forward, both gradients and RNG advance for seeds 711–713. No new convergence claim follows from these checks.

From the repository root on HOME with Torch 2.15.0+cu132 and CuTe DSL 4.9, use idle SM120 cards and a fresh directory.

```bash
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  flags=()
  if (( i == 1 )); then flags=(--reverse); fi
  python -m benchmarks.compare_projection_handoff "$out/confirm$i.json" --runtime "${flags[@]}"
  python -m benchmarks.compare_projection_replay_depth "$out/depth$i.json" "${flags[@]}"
done
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_projection_handoff "$out/hand0.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_projection_handoff "$out/series1.json" --reverse --copies 16
CUDA_VISIBLE_DEVICES=0 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  --export=sqlite -o "$out/trace0" python -m benchmarks.probe_projection_handoff "$out/trace0.json" --trace
python -m benchmarks.report_projection_handoff "$out/trace0.sqlite" > "$out/timeline.csv"
python -m benchmarks.score_nvfp4_goal
python -m pytest -q tests/test_projection_handoff.py tests/test_direct_projection.py tests/test_eden_projection.py tests/test_nvfp4_goal.py
```
