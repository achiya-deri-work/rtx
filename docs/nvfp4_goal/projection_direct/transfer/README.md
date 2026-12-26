# D512 output projection at 4,096 rows

The [conditional pipeline search](pipeline/README.md) revisits BF16 saves. D512 O at 4K reaches 1.26–1.30× MXFP8 forward over two runs per card. The 1.35× forward target remains open.

[Forward timeline](trace/README.md) compares MXFP8 and NVFP4 packing, GEMM and graph spacing on both cards. [Partial column saves](retention/partial/README.md) did not give a repeatable speedup.

**Prepacked forward improved 5.7–7.1% on the two HOME 5090s.** The faster path that retains original BF16 inputs still needs work on forward. Against the complete MXFP8 projection it reached 1.23–1.27× forward and 1.40–1.51× backward. The 1.35× forward target remains open.

The [matched save-policy study](retention/README.md) compares against the faster BF16-save path. It supersedes the joint-only tuner choices below.

## When to try cooperative GEMMs

The [direct projection](../../../../rtx/experimental_direct_projection.py) accepts `coop_3` and `coop_4` for forward when `prepack=True`, or for dX under either save policy. Each uses one group of eight math warps and a 128 × 128 tile with three or four K128 input stages. This reuses the [handoff GEMM](../handoff/README.md) when its inputs are already available. The producer and consumer run in stream order. A paired dW launch waits on that stream and rejoins before returning. Only the earlier handoff schedules request a programmatic dependent launch and wait. The compiler cache separates the launch modes and devices.

The [training tuner](../../../../rtx/autotune/eden_projection.py) gates each direction independently on SM120, K512 for that product and at most one output tile per SM. Forward reduces over input width, dX over output width. Eligible contexts advance to revision 6. Existing defaults remain unchanged. Both [GPU 0](tune0.json) and [GPU 1](tune1.json) selected `handoff_4` with cooperative dX when retaining BF16. With prepacking forced, GPU 0 selected plain forward and cooperative dX. GPU 1 selected cooperative forward and plain dX. Several eager graph samples were nearly tied. Use the held-out compiled trials below for speed claims.

## Held-out compiled comparisons

Each row compares three arms with four plans screened twice per arm on joint time. The other NVFP4 arm keeps the same retention policy. With BF16 saves it uses handoff and ordinary dX. With prepacking it uses plain or wide stores and ordinary dX. The candidate changes dX in the first comparison and forward in the second. All include fresh packing of both operands and stochastic backward. The results exclude attention, the optimizer and other model layers.

| Save policy and GPU | Selected cooperative product | F / B µs | F / B / joint vs prior NVFP4 | F / B / joint vs MXFP8 | Weakest F / B vs MXFP8 |
|---|---|---:|---:|---:|---:|
| [BF16 · 0](dx0.json) | dX 4 | 8.040 / 24.733 | 0.982 / 0.998 / 0.999 | 1.234 / 1.401 / 1.364 | 1.208 / 1.381 |
| [BF16 · 1](dx1.json) | dX 4 | 7.948 / 22.349 | 1.007 / 1.039 / 1.030 | 1.265 / 1.488 / 1.428 | 1.197 / 1.469 |
| [BF16 · 1 repeat](dx2.json) | dX 3 | 8.039 / 22.520 | 1.008 / 1.046 / 1.035 | 1.231 / 1.515 / 1.452 | 1.220 / 1.394 |
| [Prepacked · 0](prep0.json) | F 3 | 10.563 / 22.025 | 1.071 / 1.010 / 1.032 | 0.952 / 1.578 / 1.374 | 0.917 / 1.570 |
| [Prepacked · 1](prep1.json) | F 4 | 9.999 / 22.149 | 1.057 / 0.996 / 1.013 | 0.988 / 1.527 / 1.359 | 0.987 / 1.430 |

[Comparison code](../../../../benchmarks/compare_projection_transfer.py) uses 12 graph replays per sample and 16 samples per arm. The four groups run ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Times are pooled medians from the MXFP8 pairing. Ratios use the reciprocal median of the candidate-to-control ratios within groups. Changes to an unchanged direction reflect noise and schedule selection. On GPU 1 cooperative dX won all eight joint groups. GPU 0 won one of four. Prepacked cooperative forward won all eight forward and joint groups. GPU 1 reversed capture and comparison order in the first trial.

Each of the four NVFP4 candidates per comparison reproduced forward, dX, dW and RNG advancement on three new input sets. [Tests](../../../../tests/test_projection_handoff.py) also cover serial and paired streams, partial gradients, token and width gates, graph replay, tuner cache hits and packed input preservation. Torch 2.15's schema check multiplies FP8 buffers, which fails on CUDA. Packed tests compare input bytes directly and use opcheck for autograd registration, fake tensors and dynamic AOT dispatch.

## Forward alternatives on GPU 1

[Short tiles](short.json) carried the small-expert 64 × 64 and 64 × 128 layouts into this shape. Sixteen combinations of input and output buffering reached 7.686 µs at best against 6.160 µs. These screens average eight consecutive calls per replay, with 16 replays per sample and 20 retained samples.

[Direct stores](ep0.json) reorder the weight rows during packing so an MMA lane owns adjacent BF16 outputs. A vector store reverses the address permutation without another kernel. Widths 2, 4, 8 and 16, three or four input stages and 4, 8 or 16 pack warps reached 6.144 µs against 6.160. [Unrolling](epfull.json) tied. Experimental asynchronous loads with [eight](epasync.json) or [sixteen](epasy16.json) math warps reached 6.160 and 6.400 µs respectively. Those extra screens used temporary kernels. An independent 16-warp producer-consumer variant stalled and was terminated. No such schedule enters the tuner.

The [first compiled](lane1.json) and [repeat](lane2.json) four-element direct-store comparisons gained 1.25% and 0.67% forward over handoff. Joint gains of 0.73% and 0.02% were too small to justify this additional permutation in the runtime. The [benchmark](../../../../benchmarks/probe_projection_transfer.py) retains the short-tile and direct-store probes.

## Reproduce

Use Torch 2.15.0+cu132 and CuTe DSL 4.9 on idle SM120 cards. The three registered comparisons below also exercise bitwise checks and the new scheduling paths.

```bash
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  flags=()
  if (( i == 1 )); then flags=(--reverse); fi
  python -m benchmarks.compare_projection_transfer "$out/dx$i.json" --vec 0 "${flags[@]}"
  python -m benchmarks.compare_projection_transfer "$out/prep$i.json" --prepack "${flags[@]}"
  python -m pytest -q tests/test_projection_handoff.py -k tuner --basetemp="$out/tune$i"
done
python -m benchmarks.compare_projection_transfer "$out/dx2.json" --vec 0
python -m benchmarks.compare_projection_transfer "$out/lane1.json" --vec 4 --reverse
python -m benchmarks.compare_projection_transfer "$out/lane2.json" --vec 4
python -m benchmarks.probe_projection_transfer "$out/short.json" --short
python -m benchmarks.probe_projection_transfer "$out/ep0.json"
python -m pytest -q tests/test_projection_handoff.py tests/test_direct_projection.py tests/test_eden_projection.py
```

The [earlier fixed-token scale check](fit/README.md) changed arithmetic separately from the scheduling work above.
