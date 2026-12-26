# E128 stochastic rounding without the temporary scale draws

Keep the existing per-head QKV and whole O optimizer policy. [Splitting O along the input heads](output_heads/README.md) reduced clipping but worsened loss and accuracy on all three seeds at each precision.

The [eight-snapshot comparison](average/README.md) improved validation scores on both precisions across three seeds per optimizer. The native Muon loss gap widened slightly under matched averaging.

The [E128 64-update finish](finish64/README.md) isolated training from evaluation. Keeping NVFP4 training and evaluating in MXFP8 passed both frozen endpoint limits on Muon and AdamW. On Muon it lowered mean late loss by 0.00283. Switching the last 64 training updates added only 0.00013 more improvement and cost 0.71% of warm training time. Fully NVFP4 evaluation still missed both Muon limits. Use the actual deployment precision for reporting.

The [last-block forward study](last_forward/README.md) kept NVFP4 projection gradients. Switching the last QKV and O forward to MXFP8 helped AdamW on average. Muon still missed both fixed-data quality margins.

The [step timing audit](transfer/README.md) measured 1.3062× MXFP8 in the E128 32K training graph and 1.3061× through host metric readback. It also checks the same rounding scheme on E128 at 64K and E64 with eight active experts.

[Protocol](protocol.md) · [Interleaved timings](replay.csv) · [Projection experiment](../neighbors/README.md)

**The 32K E128 decoder cleared 1.30× MXFP8 for each optimizer and seed.** It did so with ordinary 4/6 forward scaling and the same stochastic rounding decisions as before. All eight interleaved timing groups cleared the target, as did 173 of 174 sustained 100-update windows. These are results for this specific model on HOME. The benchmark pass is opt-in.

## Sustained training and held-out results

[All training runs](performance.csv) · [Window statistics](sustained.csv) · [All readouts](points.csv) · [Per-seed changes](late.csv) · [Quality tests](summary.csv) · [Time to match](crossings.csv)

| Optimizer | MXFP8 targets/s | Prior NVFP4 | Inline NVFP4 | Mean × MXFP8 | Seed range | Windows ≥1.30× |
|---|---:|---:|---:|---:|---:|---:|
| Muon | 841,942 | 1,089,538 | **1,105,537** | **1.313×** | 1.310–1.317× | 86/87 |
| AdamW | 897,244 | 1,186,226 | **1,206,475** | **1.345×** | 1.343–1.346× | 87/87 |

The sustained comparisons reuse the [12 ordinary control runs](../neighbors/README.md). Each timing spans 2,900 updates after 100 warmups, measured with CUDA events and excluding compilation, logging and validation. Mean speedups use ratios within each seed. Every NVFP4 seed was faster than its ordinary NVFP4 control. The one subthreshold window reached 1.295× under Muon on seed 711. The independent interleaved comparisons below control for timing drift. The main effect is a backward improvement.

All **23,368** overlapping per-step training triplets (loss, accuracy and gradient norm) were identical to ordinary NVFP4. All 180 fixed-token validation checkpoints matched it exactly on both the native and common BF16 readouts. This includes Muon seed 713 beyond the known step-525 issue in the older grouped solver. These are repeat trajectories for the same seeds. They provide no additional independent samples of model quality.

| Optimizer | Matched by | Native Δ loss | Native Δ accuracy (pp) | Common BF16 Δ loss | Common BF16 Δ accuracy (pp) |
|---|---|---:|---:|---:|---:|
| Muon | Tokens | +0.00827 | −0.238 | +0.00554 | −0.155 |
| Muon | GPU time | −0.01445 | +0.453 | −0.01712 | +0.534 |
| AdamW | Tokens | +0.00510 | −0.149 | +0.00319 | −0.089 |
| AdamW | GPU time | −0.02295 | +0.671 | −0.02485 | +0.732 |

Changes are inline NVFP4 minus MXFP8, averaged within each seed over the last five validation readings and then over the three seeds. At equal data the fixed step-3,000 endpoint still misses the Muon quality margins and passes AdamW. At equal GPU time the faster recipe processed more tokens, winning on both metrics and both readouts in all 30 comparisons. The largest budget mismatch was under 0.019%. At the final measured budget the Muon runs reached 3,903–3,924 updates and AdamW reached 3,991–4,002. The first sampled point matching both native MXFP8 endpoint metrics and retaining them through the final readout took 10.3–13.8% less training GPU time.

| Optimizer | Mean setup MX / inline (s) | Mean replay allocation peak MX / inline (MiB) | Updates clipped MX / inline |
|---|---:|---:|---:|
| Muon | 12.24 / 15.69 | 4,452 / 3,624 | 14.89% / 12.97% |
| AdamW | 11.56 / 14.79 | 5,144 / 4,315 | 0.011% / 0.034% |

Setup includes graph capture and compilation with the local caches. Replay peaks include resident data and a separate evaluation model and exclude allocation peaks during setup. Ordinary NVFP4 had higher measured replay peaks in the earlier sequential process. Running the neighboring-scale arm in a fresh process also gave similar peaks to inline rounding, so this comparison cannot attribute a VRAM saving to the rewrite.

## Full updates at 32K

The four-block D768 decoder uses 128 H128 experts, top four, a shared H512 branch, RMS prenorm, QK normalization, FP32 rotary tables and deterministic causal BF16 attention. Both precision arms use BF16 router projections with FP32 accumulation, the same data, decoder and optimizer settings, and the same SiTU gates. MXFP8 and NVFP4 apply to both directions of QKV, O, the routed bank and the shared branch. NVFP4 uses ordinary 4/6 forward and stochastic MS-EDEN backward. The new scheduling choice is experimental and disabled by default.

The reference and candidate in each row ran together on a single HOME RTX 5090. GPU 1 ran Muon with AdamW for the other parameters. GPU 0 ran AdamW alone. The ratio divides the two median step times. Phase samples use the last update of each timed block. Speedups across rows come from different processes and should not be multiplied together.

| Optimizer | Inlined draws | Reference | Reference ms | Candidate ms | F+B | Whole update | Four groups |
|---|---|---|---:|---:|---:|---:|---:|
| Muon | QKV + O | [NVFP4](seed_muon.json) | 30.395 | 30.163 | 1.010× | 1.008× | 1.0078–1.0080× |
| AdamW | QKV + O | [NVFP4](seed_adamw.json) | 27.783 | 27.584 | 1.008× | 1.007× | 1.0069–1.0074× |
| Muon | QKV + O | [MXFP8](mx_muon.json) | 39.068 | 30.120 | 1.378× | 1.297× | 1.293–1.304× |
| Muon | QKV + O + both SiTU branches | [NVFP4](all_muon.json) | 30.345 | 29.897 | 1.020× | 1.015× | 1.0149–1.0154× |
| Muon | QKV + O + both SiTU branches | [MXFP8](all_mx_muon.json) | 39.070 | 29.890 | 1.390× | **1.307×** | 1.304–1.313× |
| AdamW | QKV + O + both SiTU branches | [MXFP8](all_mx_adamw.json) | 36.675 | 27.350 | 1.398× | **1.341×** | 1.334–1.344× |

In the direct Muon ablation the backward phase fell from 13.489 to 13.025 ms. Forward stayed at 10.40 ms and clipping plus update at 6.45 ms. At 1,096,298 targets/s the full Muon step saves 0.164 ms beyond the 1.30× threshold for the measured MXFP8 time. The optimizer still takes about 22% of NVFP4 time.

The controlled runs used seed 711, 12 initial updates plus 16 blocks of 32 per arm. Use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB, with four seconds between groups. Reverse the mapping on GPU 1. Each graph includes device batch copies, metrics, clipping, the optimizer and new weight preparation. Timing excludes setup and validation. The CSV includes p50, p95 and p99 of the 16 block averages. These percentiles describe blocks and cannot bound the latency of an individual step.

## How it works

With the pinned PyTorch 2.15.0+cu132 compiler and CuTe DSL 4.9.0, Inductor draws a single vector of 64-bit seeds for the compiled backward graph. Each original uniform array has a different seed ordinal. The post-gradient pass preserves this vector and all ordinals. A lane that rounds a block scale regenerates the corresponding Philox sample by its logical flat index. This happens before any scale layout permutation. There is no second generator, stream or persistent workspace.

| Operation | Kept materialized | Draws regenerated on chip | Removed writes per update |
|---|---|---|---:|
| QKV and O | Batched seed vector | The two gradient orientations start at offsets 256 and 256 + MN/16. The unused prefix stays reserved. | 192 MiB + 8 KiB |
| Shared SiTU | 512 sign draws per block | Four contiguous scale arrays at their original split offsets | 112 MiB |
| Routed SiTU | 512 sign draws per block | Four scale arrays including one shared draw per token and channel group for all four route copies | 184 MiB |

This removes 511,713,280 bytes of logical writes plus the associated reads. These are array volumes. Cache residency, buffer reuse and compiler scheduling determine the actual DRAM traffic and peak allocation. The graph rewrite is limited to the observed static schedules. The runner rejects a missing transform. Other Torch versions, eager execution, other seed lowerings and different geometries need separate qualification.

## Checks

The projection tests compare payload bytes, both packed scale orientations, factors, partner operands and partial gradients against the original compiled implementation. The SiTU tests cover both partners in each branch and the four-route scatter, including zeros. Tests change the input storage contents between graph replays and compare generator state and other random outputs. The same-precision timing runs check model parameters, optimizer state, RNG state, training history and validation at updates 12, 140, 268, 396 and 524. The MXFP8 speed comparisons check each arm against its own seed-711 training prefix.

## Reproduce the paired comparisons

Use the [study environment](../../../protocol.md) and the designated optimizer and card above. Use a fresh OUT directory. The 32K schedules and reference histories come from the adjacent [control study](../neighbors/protocol.md).

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
python -m pytest -q tests/test_situ_projection_rng.py tests/test_situ_partner_rng.py tests/test_situ_projection_rng_report.py
python -m benchmarks.compare_situ_projection_rng "$opt" "$OUT/seed_$opt.json"
if [ "$opt" = muon ]; then
    python -m benchmarks.compare_situ_projection_rng muon "$OUT/mx_muon.json" --mx
    python -m benchmarks.compare_situ_projection_rng muon "$OUT/all_muon.json" --roles qkv o shared routed
fi
python -m benchmarks.compare_situ_projection_rng "$opt" "$OUT/all_mx_$opt.json" --mx --roles qkv o shared routed
```
