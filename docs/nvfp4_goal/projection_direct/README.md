# Direct BF16 operands for NVFP4 projection backward

[Dependent launch for D512 O](handoff/README.md) improved compiled forward plus backward by 3.6–3.7% over the wide-store Direct control. Against MXFP8, forward reached 1.238–1.259× and backward reached 1.400–1.471×. Forward remains below target.

[Hadamard × scale policy](hadamard_fit/README.md) tested single-product NVFP4 on the four-seed Muon recipe. RHT128 with stochastic EDEN reduced gain error but increased relative L2 error and missed ordinary 4/6 on late validation. Keep the original 4/6 control.

[Forward correction study](forward_correction/README.md) tests five ways to stabilize Muon with the original direct backward, RMS prenorm and QK norm. Adding both NVFP4 residual products reduced mean final validation loss from 0.83544 to 0.82952. The [larger grouped Muon trials](matrix_muon/README.md) separately identify limits on batching logical matrices.

[Grouped five-iteration Muon](grouped_muon/README.md) improved full D512 training speed by 17.0–17.6% under replay and 27.7–32.9% under ordinary dispatch. All eight 3,000-step trajectories matched their stock controls exactly.

[Muon update diagnostics and paired training](updates/README.md) found that fewer Newton–Schulz iterations reduced the one-step discrepancy between precisions. The four-seed experiment still favored five iterations for both MXFP8 and NVFP4.

[Forward-only rotation](rotation/README.md) held the direct backward rule fixed. At 3,000 Muon steps the original NVFP4 loss was 0.83312, static RHT16 reached 0.83793 and refreshing signs every step reached 0.84099. Retain the original forward fit.

[Full Muon update replay](muon_replay/README.md) gave stochastic NVFP4 projections a 2.8% throughput advantage over replayed MXFP8 in the interleaved D512 test on each 5090. Both models used NVFP4 SiTU and BF16 attention. The optimizer consumed about 56% of replay time.

**4K D512 QKV and GQA pass 1.35× forward and 1.20× backward on both HOME 5090s.** The output projection still misses forward. The [speed scorecard](../coverage.csv) uses this experimental arithmetic on the four rows here. All other projections keep their existing policies.

[Projection](../../../rtx/experimental_direct_projection.py) · [CuTe kernels](../../../rtx/kernels/eden_direct.py) · [Tuner](../../../rtx/autotune/eden_projection.py) · [Tests](../../../tests/test_direct_projection.py)

[The 3,000-step Muon comparison](duration/README.md) reversed the [600-step projection result](scales.md). The original stochastic NVFP4 schedule finished at 0.83312 loss, the forward refit with nearest rounding at 0.83658, and MXFP8 at 0.82680. The faster isolated kernels gave no sustained throughput gain in ordinary compiled training. Keep the refit and nearest rounding in experiments.

[Single-group output stores and concurrent RNG](wave.md) tested two ways to save time without dropping stochastic rounding. The combined O schedule gained 1.5–1.7% on median joint time but missed the forward threshold.

## Where to prepare the operands

The previous fixed policy decoded already quantized rows, rotated both operands using randomized Hadamard signs and requantized. Direct uses the original BF16 matrix to fit each orientation independently. Forward rows and backward columns both choose between peak divided by 4 and peak divided by 6 over blocks of 16. The fixed outer factors of 2⁻⁷ for X and 2⁻¹⁰ for W can clip outliers. The dY pack still uses MS-EDEN and stochastic scale rounding. There is no rotation. We reserve the previous 256 sign draws so changing the schedule preserves the CUDA RNG sequence.

- With prepack enabled, forward reads BF16 once per 32 × 128 tile, writes both orientations and saves the two packed column layouts. Saved payloads cost 9/16 bytes per original element.
- With prepack disabled, forward packs rows alone. Autograd retains references to the two original BF16 tensors. Backward reads them in 32 × 64 tiles and packs columns on the same grid as the final dY scale rounding. These CTAs own disjoint outputs. This can extend activation lifetimes. It avoids a second copy of the model weight when the original BF16 weight remains resident.

In [kernel traces](prfp2.json), preparing both orientations at 4K D512 QKV took 5.17 µs against 2.59 µs for rows alone. A [warp transpose](warp.txt) matched the bytes and was slower. [GEMM tile screens](prtile0.json) and [pack timing screens](prlate1.json) motivated delayed packing for the small projections. The trace omits MXFP8 backward because concurrent kernels did not have a stable event order. All end-to-end comparisons include it.

## Serial projection timing

[Comparison driver](../../../benchmarks/compare_direct_projection.py) · [GPU 0](dir0.json) · [GPU 1 reversed](dir1.json) · [p50, p95 and p99](../scorecard.csv)

Torch 2.15.0+cu132, CuTe DSL 4.9. Fullgraph Inductor with separate forward and backward CUDA Graphs. All three arms start with BF16 operands. Four training plans per arm are screened in both orders, then selected by total time before paired measurement. The new arm uses delayed packing throughout this comparison. The MXFP8 baseline uses MXFP8 in both directions. The other control uses the earlier fixed NVFP4 path. Three changing draws per plan matched the [forward-prepared experiment](../forward_save/README.md) exactly for output, both gradients and final RNG state. Each pair uses ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups, 16 observations per arm and 12 replays per observation. Ratios are control time divided by direct time.

| GPU | Projection | F vs MX | B vs MX | F+B vs MX | F+B vs prior NV | Lowest F / B vs MX |
|---|---|---:|---:|---:|---:|---:|
| 0 | 4K D512 QKV | 1.521× | 1.289× | 1.350× | 1.129× | 1.507 / 1.240 |
| 0 | 4K D512 GQA | 1.425× | 1.186× | 1.256× | 1.093× | 1.404 / 1.178 |
| 0 | 4K D512 O | 1.074× | 1.297× | 1.240× | 1.114× | 1.031 / 1.289 |
| 0 | 8K D768 O | 1.657× | 1.529× | 1.561× | 1.099× | 1.639 / 1.490 |
| 1 | 4K D512 GQA | 1.416× | 1.157× | 1.222× | 1.062× | 1.397 / 1.127 |
| 1 | 4K D512 QKV | 1.426× | 1.284× | 1.324× | 1.100× | 1.394 / 1.280 |
| 1 | 8K D768 O | 1.558× | 1.590× | 1.581× | 1.136× | 1.552 / 1.585 |
| 1 | 4K D512 O | 1.135× | 1.283× | 1.253× | 1.109× | 1.100 / 1.281 |

## Concurrent gradient products

[GPU 0](fork0.json) · [GPU 1 reversed](fork1.json) · [Nine-plan screen](dfork0.json) · [Kernel intervals](forkprof.json)

The two gradient products have no data dependency once their inputs are packed. The smaller dW grid leaves room for dX. The new schedule enqueues dW on a side stream, launches dX on the caller and joins before returning. Both products retain the original quantization, accumulation and rounding. Each caller warms its own streams before capture. Single-gradient calls skip the fork. Serial remains the default.

The new paired runs repeat the method above. The extra control is serial Direct, with the same four candidate configurations except for stream order. Each arm picks its own best joint schedule before paired measurement. Independent selection can change forward timing even though the stream change applies only in backward.

| GPU | 4K D512 | F vs MX | B vs MX | F+B vs MX | F+B vs serial Direct | Lowest F / B vs MX |
|---|---|---:|---:|---:|---:|---:|
| 0 | GQA | 1.447× | 1.282× | 1.330× | 1.044× | 1.445 / 1.276 |
| 1 | GQA | 1.430× | 1.330× | 1.367× | 1.064× | 1.414 / 1.320 |
| 0 | O | 1.048× | 1.397× | 1.301× | 1.042× | 1.042 / 1.386 |
| 1 | O | 1.172× | 1.425× | 1.357× | 1.069× | 1.114 / 1.406 |

With the same 64 × 64 dW tile on both paths, median overlap over 16 profiled replays was 9.81 µs for GQA, 7.73 µs for O and 9.01 µs for QKV. Serial overlap was zero. Kernel durations can increase when sharing SMs, so only the uninstrumented comparisons count toward coverage. Serial QKV was slightly faster in the initial screen. QKV and 8K D768 O retain their previously measured serial schedules in the scorecard.

A [separate 4K O forward screen](forkofwd.json) checked 12 non-pingpong schedules against two existing schedules. All 14 produced identical BF16 outputs. The fastest alternative took 4.512 µs versus 4.446 µs with wide stores. These medians cover prepacked GEMMs, ten samples of 64 replays each. The complete forward still needs to save 2.14 µs on GPU 0.

### Using the experimental tuner

```python
from dataclasses import asdict
from rtx.autotune.eden_projection import tune_direct_projection
from rtx.experimental_direct_projection import direct_projection

selection = tune_direct_projection(x, weight)
y = direct_projection(x, weight, **asdict(selection.config))
```

Tune before compilation. Pass `prepack=False` or `prepack=True` to the tuner to pin retention. [Revision 7](transfer/retention/README.md) tunes each phase independently per save policy, then checks both together. With at least four proposals the default search compares both policies. Use `objective="forward"` for the standalone forward screen. Within each save policy, automatic and pinned searches reuse compatible phase records. The cache is separate from RHT16. Its winner can differ from the four-plan compiled schedule above. Before stream tuning, in [eight-trial searches](cachefirst.json), QKV and 4K O retained BF16 while GQA and 8K O prepacked. A [fresh process](cachesecond.json) reloaded all four choices with zero evaluations in 2–5 ms each, excluding subsequent kernel initialization.

Cache revision 2 adds the stream order. The [new eight-trial searches](forkfirst.json) chose delayed packing and dW first on all four shapes. A [fresh process](forksecond.json) restored all four in 2.2–5.3 ms with zero trials. The tuner runs eager CUDA Graphs, so confirm choices in the compiled workload.

## Matched training with serial Direct

The [D512 training driver](../../../benchmarks/train_direct_projection.py) changes only the two attention projections. The 18.23M decoder uses six layers, eight heads, 512 positions, batch eight, NVFP4 SiTU H1280, RMSNorm, QK norm and BF16 attention. Seeds 711–713 rotate the three arms. Each run covers 600 updates and 2,457,600 TinyStories byte targets with 65,536 held-out targets at each evaluation. The [raw trajectories](dirtrain/) record data and initialization hashes, optimizer settings, gradient norms and clipping. The common readout uses BF16 on trained weights. Mean training rates exclude evaluation and the first 100 steps. All optimizer updates are included.

| Optimizer | Projections | Native loss | Accuracy | BF16 loss | k targets/s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|
| Muon + AdamW | MXFP8 | 0.99838 | 69.376% | 0.99457 | 326.4 | 0.784 |
| Muon + AdamW | Prior NVFP4 | 1.01230 | 68.869% | 1.00742 | 291.0 | 0.750 |
| Muon + AdamW | Direct | 1.01156 | 68.937% | 1.00670 | 299.5 | 0.782 |
| AdamW | MXFP8 | 1.09581 | 66.580% | 1.09436 | 523.6 | 0.848 |
| AdamW | Prior NVFP4 | 1.09839 | 66.522% | 1.09582 | 434.5 | 0.816 |
| AdamW | Direct | 1.09503 | 66.647% | 1.09133 | 444.6 | 0.845 |

All runs were finite. Direct improved on the previous NVFP4 mean loss with both optimizers. Relative to MXFP8, the AdamW loss difference was −0.00078, while the Muon difference was +0.01318. Three short seeds do not demonstrate equivalence. Ordinary compiled training remained slower than MXFP8 despite faster isolated layers.

### Full-step replay

[Runner](../../../benchmarks/profile_direct_projection.py) · [GPU 0](dirreplay0.json) · [GPU 1 reversed](dirreplay1.json)

With AdamW, capturing the full update reverses the ranking on both cards. Direct NVFP4 is **7.1–7.3% faster than MXFP8 under replay**. Relative to previous NVFP4 the gain is 0.9–1.5%. This measures the entire decoder including input copy, FP32 optimizer state, clipping and update. Seed 711, deterministic algorithms, uninitialized memory fill disabled. Each cell has 16 samples of eight updates, with alternating dispatch modes and rotated policy order. The two columns report median time per update in ms. Raw data also includes p95 and p99.

| GPU | Projections | Compiled | Replay | Replay k targets/s |
|---|---|---:|---:|---:|
| 0 | MXFP8 | 8.026 | 4.292 | 954.4 |
| 0 | Prior NVFP4 | 9.620 | 4.043 | 1,013.1 |
| 0 | Direct | 9.428 | 4.006 | 1,022.4 |
| 1 | MXFP8 | 7.688 | 4.171 | 981.9 |
| 1 | Prior NVFP4 | 9.133 | 3.946 | 1,038.1 |
| 1 | Direct | 8.950 | 3.889 | 1,053.2 |

For each arithmetic policy, the ordinary and captured steps matched model parameters, FP32 masters, AdamW steps and moments, and CUDA RNG state after warmup, verification and the last timed sample at step 139. Three verification updates also matched loss and gradient norm exactly. The final master hashes for each policy matched across cards. This is a short dispatch comparison. The 600-update quality experiment used ordinary compiled training. No Muon replay speedup is inferred.

## Reproduction

Use private output and tuning directories on idle cards. The GPU suite covers operator contracts, both saved layouts, misaligned inputs, partial gradients, fresh operands, stochastic replay and cache isolation. The scorecard tests require both boards and reject choosing a slower baseline.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.screen_direct_overlap "$out/dfork0.json"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.screen_direct_overlap "$out/forkofwd.json" --forward
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_direct_overlap "$out/forkprof.json"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_direct_projection "$out/fork0.json" 4 0 --parallel
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_direct_projection "$out/fork1.json" 4 0 --reverse --parallel
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_direct_projection "$out/dir0.json" 1 4 0 3
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_direct_projection "$out/dir1.json" 4 1 3 0 --reverse
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tune_direct_projection "$out/forkfirst.json" "$out/cache"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tune_direct_projection "$out/forksecond.json" "$out/cache" --hot
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_direct_projection "$out/dirtrain" muon
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_direct_projection "$out/dirtrain" adamw
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_direct_projection "$out/dirreplay0.json" "$out/dirtrain"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.profile_direct_projection "$out/dirreplay1.json" "$out/dirtrain" --reverse
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_direct_projection.py tests/test_eden_projection.py tests/test_eden_forward_save.py tests/test_nvfp4_goal.py
```

To check the original training hashes, apply [the pre-overlap source patch](before_overlap.patch) in a scratch copy first. Use `python -m benchmarks.train_direct_projection docs/nvfp4_goal/projection_direct/dirtrain adamw --report` and repeat with `muon` to check the saved training trajectories against this source revision. For the scratch screens only, apply [the isolated probe patch](probes.patch) in a scratch copy. Run `python -m benchmarks.direct_probe_prfp2 "$out/prfp2.json"`, `python -m benchmarks.direct_probe_projtiles "$out/prtile0.json" 1 4 0 3 2`, `python -m benchmarks.direct_probe_projlate "$out/prlate1.json" 1 4 0 3 2` and `python -m benchmarks.direct_probe_check_ax` on the indicated devices. The registered layers have no dependency on the patch.
