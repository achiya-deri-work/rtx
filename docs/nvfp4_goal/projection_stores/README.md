# Output stores and weight-gradient depth on SM120

**The 16K D768 O projection now clears both targets on the two HOME 5090s.** The [scorecard](../coverage.csv) uses the forward-only independent store with the original backward. All three D512 cases still miss at least one threshold. This is a layer comparison with weight and input packing included.

## 16K output projection

Use `eden_projection(x, w, packing="fixed", k128=False, joint_dy=True, join=True, fused_peaks=True, dw_tile="64x128", wide_store=True)`. The experimental [projection](../../../rtx/experimental_eden_projection.py) keeps the previous default. Fixed outer factors can clip large outliers. Both NVFP4 arms have identical scales and rounding. The MXFP8 arm uses the previous selected schedule for the full linear in both directions.

The [kernel](../../../rtx/kernels/pingpong.py) replaces two 64 × 32 stores per math group in flight with one 64 × 64 store each. The groups maintain ordered MMA and issue stores independently. Each group's next acquire completes the previous TMA read before the group overwrites its stage. Both groups drain on exit. [Shared memory ownership](store-map.md) and [offline instruction counts](code.json) show the disjoint allocation and generated code. The wide version halves static 2D stores from 16 to 8 without changing 168 registers per thread or introducing local memory.

| Capture order after MXFP8 | Board | Forward / MX | Backward / MX | Joint / MX | Lowest forward group | F / prior NV | B / prior NV | Joint / prior NV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Prior first](regstore0.json) | 0 | 1.393 | 1.778 | 1.675 | 1.378 | 1.005 | 0.987 | 0.993 |
| [Prior first](regstore1.json) | 1 | 1.368 | 1.791 | 1.675 | 1.362 | 1.015 | 0.984 | 0.992 |
| [Wide first](revstore0.json) | 0 | 1.390 | 1.800 | 1.689 | 1.388 | 1.004 | 1.008 | 1.007 |
| [Wide first](revstore1.json) | 1 | 1.357 | 1.808 | 1.686 | 1.351 | 1.003 | 1.012 | 1.010 |

The two first rows are the designated primary and repeat. The capture-order check also passed every group. Forward was consistently a little faster. Joint time was sensitive to capture order, with the advantage going to the earlier NVFP4 graph. This does not establish a combined speedup over the incumbent. GPU 1 had only 0.0014× of headroom in the narrowest forward group.

Outputs, dX, dW and CUDA RNG state matched the original NVFP4 graph exactly across three new draws per comparison. The [stream test](../../../tests/test_eden_projection.py) replays two shapes on separate streams with changed operands and NaN-poisoned outputs. The graph comparisons use fullgraph Inductor. Each comparison interleaves ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. Each arm has 16 observations of 12 replays. See the [phase medians and tails](../scorecard.csv) for every arm.

### Joint training search

The [tuner](../../../rtx/autotune/eden_projection.py) adds a K256 pair to the initial plans for eligible multiwave outputs. K128 stays available. Cache revision 2 separates the expanded search. Both searches evaluated the wide stores on trial four and retained another plan. The table uses eager graph medians for joint time. The scorecard measures an explicit schedule against the two separate phase targets.

| Board | K256 ordinary µs | K256 wide µs | Selected | Search s | Cache hit ms |
|---|---:|---:|---|---:|---:|
| [0](tune0.json) | 144.128 | 144.165 | K256 ordinary with fused peaks | 7.81 | 2.04 |
| [1](tune1.json) | 137.555 | 137.556 | K128 ordinary without fused peaks | 7.69 | 1.27 |

The searches preserved caller RNG state and repeated with zero evaluations. For reproduction, seed Torch with 730, create the same BF16 inputs as [the comparison](../../../benchmarks/compare_projection_store.py) and call `tune_eden_projection(x, w, packing="fixed", output_dir=fresh_directory)` twice.

## Why the 4K shapes remain open

The first [output](sto0.json) and [dW](dwd1.json) single-kernel graphs showed medians near multiples of 2.048 µs. To reduce launch quantization, chain eight calls within each graph. Use 16 shuffled samples of 48 calls for [output](chsto0.json) and 64 for [dW](chdwd1.json). These are prepared operands with warm reuse. Choose candidates for separate end-to-end tests from the screens.

| Projection | Prepared output µs, base → trial | dW µs, base → trial | Full F / MX | Full B / MX | Full B / prior NV |
|---|---:|---:|---:|---:|---:|
| [O 512](sfo.json) | 4.865 → 4.613 | 6.171 → 6.146 | 1.153 | 1.215 | 1.077 |
| [GQA 768](sfo.json) | 6.437 → 6.399 | 7.376 → 7.166 | 1.415 | 1.090 | 1.006 |
| [QKV 1536](sfq.json) | 10.272 → 10.228 | 8.968 → 8.968 | 1.455 | 1.139 | 1.046 |

Full O and GQA ran on GPU 1, QKV on GPU 0. O had a backward group at 1.178× and missed forward in all groups. These exploratory combinations include the earlier [partner transpose](../dense_tiles/README.md), so full improvements cannot be attributed to output or dW changes alone. QKV retained its original dW. O used six K128 input stages and GQA used four K256 stages. The largest dW saving was 0.21 µs. Focusing on this knob alone leaves most of the short-shape deficit intact.

The initial 16K [GPU 0](sf0.json) and [GPU 1](sf1.json) probes changed both the forward and same-shape dX. The registered version isolates forward. Keep the remaining probes outside runtime dispatch.

## Reproduce

Run each registered comparison on GPU 0 and 1 with fresh files in the project environment.

```bash
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
python -m benchmarks.compare_projection_store "$out/regstore$GPU.json"
python -m benchmarks.compare_projection_store "$out/revstore$GPU.json" --reverse
python -m pytest -q tests/test_eden_projection.py tests/test_nvfp4_goal.py
```

For just the exploratory kernels, use a scratch copy. The [first patch](before_stores.patch) restores the exact pre-registration training sources also used for the [3,000-step study](../duration/README.md). The [second patch](probes.patch) adds the isolated probes. The chained screens supersede the initial single-call screens.

```bash
git apply docs/nvfp4_goal/projection_stores/before_stores.patch
git apply docs/nvfp4_goal/projection_stores/probes.patch
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_eden_store "$out/chsto0.json" o16 o qkv gqa
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_eden_dw_depth "$out/chdwd1.json"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_eden_store "$out/sfq.json" qkv --mode tail --partner
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_eden_store "$out/sfo.json" o gqa --mode wide_ind --partner
CUDA_VISIBLE_DEVICES=$GPU python -m benchmarks.probe_eden_store "$out/sf$GPU.json" o16 --mode wide_ind
mkdir "$out/cubin"
CUTE_DSL_ARCH=sm_120a CUTE_DSL_KEEP=cubin CUTE_DSL_DUMP_DIR="$out/cubin" python -m benchmarks.inspect_eden_store "$out/static" /usr/local/cuda-13.2/bin/cuobjdump
```
