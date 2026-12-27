# Packed training with 65–256 slots

This follows the [pooled MoE qualification](../pooled/README.md). The measurements use RTX 5090s, Torch 2.15.0+cu132 and CuTe DSL 4.9.0 on a working tree based on 9b2f4c4.

## P3 · Shape support

* Standard-scale CuTe MXFP8 attention now admits 1–256 sequence slots, including empty slots and independent query and memory offsets. Host bounds remain in [1,8192]. Keep valid contiguous int32 offsets on device and regenerate compact FP32 rotary tables at the actual boundaries. The projected path above 64 slots requires Q/K normalization, fixed tables, saved output and BF16 projection backward. Legacy panel schedules, custom score scales and the prepared inference cache keep their existing limits.
* Device launches already use the batch count. The forward and backward rasters legalize incomplete groups. Signed index checks cover token/head products, joint QKV and input spans. Model width, strides and available memory still limit large packs. A 256-slot cap does not imply 256 sequences of length 8,192 at every width.
* Direct optimizer-owned NVFP4 QKV, O and RMSNorm producers pad only a partial final panel to 128 rows before schedule selection. Slicing restores T before attention and automatically supplies zero padding to the projection adjoint. The aligned path avoids the pad. Stochastic comparisons must match the physical draw count. The benchmark-only fixed fused rotary adapter still needs aligned panels.

## P4 · How to tune

```python
# x contains 51,200 real BF16 rows. cu is the current pack's CUDA int32 offsets.
profiles = [[512] * 100, [196, 256, 576, 1020] * 25, [0, 0, 1024, 1024] * 25]
policy = rtx.AutotunePolicy(max_trials=6, max_seconds=100, calls_per_sample=2)
moe.router.autotune_(x, cu_seqlens=cu, workload_samples=profiles, tuning_policy=policy)
attn.autotune_(x, cu_seqlens=cu, max_seqlen=1024, sin=sin, cos=cos,
               workload_samples=profiles, tuning_policy=policy)
```

Construct the MoE with `routing_scope="sequence_sinkhorn_pooled"` and the attention module with `autotune="balanced"`. Bind an RTX optimizer before calibration if it owns projections. Run the example eagerly before compilation, with gradients enabled. The attention module then tunes rotary CuTe attention on its actual projected layout. The optimizer retains responsibility for projection schedules. Separate query and memory streams take pairs of lengths per pack.

The router's explicit search varies the CTA width and expert grouping across the forward and adjoint. It compares log mass, probability and score gradients against the seed. Timing excludes the unchanged hard assignment. Hold T and slot count fixed across routing samples. Frequencies weight timing, and each promoted schedule must complete every sample. The default remains available without calibration. A warmed router binds the most recently selected distribution for each device, T, slot count and phase. A new distribution can be warmed explicitly. Replays never read lengths back to the CPU.

The persistent key for pooled transport and for wide attention ignores slot permutations, preserves repetitions and empty slots, and sorts cross-attention lengths as pairs. Measurement uses original orders. The [tuning data](tuning.json) cover uniform, skewed, image-like and half-empty packs. The small search selected 256 threads and eight column groups in both passes, up from 128 and four. Attention kept the native schedule. Calibration took 3.25 s for Sinkhorn and 3.93 s for attention. Looking up reversed profiles in a fresh process took 10.2 and 1.9 ms respectively, excluding process startup and input allocation.

| Pack | Sinkhorn F+B | Complete router F+B on reversed packs |
|---|---:|---:|
| Uniform | 1.36× | 1.066× |
| Skewed | 1.40× | 1.076× |
| Image-like | 1.33× | 1.068× |
| Half empty | 1.43× | 1.092× |
| All empties first | — | 1.082× |
| Held-out 32, 448, 576, 992 | — | 1.076× |

[Complete router samples](stress.json) include affinity, assignment, metadata and backward on GPU 1. Four interleaved blocks each contain four observations per arm of four graph replays. The same selected schedule won when the empty slots were grouped. Keeping the seed is simpler, especially for a single short run. The effect on training is small enough to keep calibration opt-in.

## Full training replay

Each arm restored the same 1B continuation checkpoint and alternated uniform and uneven boundaries across 100 updates. All ran 51,200 real tokens per update, 100 slots, E100 top-4, 12 layers, NVFP4 experts and projections, MXFP8 attention and prepacked Muon. Timing covers the optimizer and table updates. The first five steps are excluded. Device usage includes graph reservations at replay end. The first row is the earlier two-group control.

| GPU 0 | Median ms | P95 | P99 | Tokens/s | VRAM GiB |
|---|---:|---:|---:|---:|---:|
| Two groups of 50 | 217.01 | 218.42 | 218.90 | 239,477 | 24.18 |
| Single 100-slot call | 215.50 | 217.09 | 217.42 | 241,165 | 24.69 |
| Single call with profile winners | 214.11 | 215.94 | 216.02 | 242,536 | 24.65 |

The observed difference over two groups is +1.28% and +0.47 GiB. These separate runs establish functionality and give a throughput estimate. They cannot resolve a sub-percent gain reliably. The calibrated arm also changes the inverse rotary schedule from 2 to 1. The private-scratch reference on GPU 1 serves as a correctness comparison only.

The single-call control matched the earlier first-step signature. Comparing tuned routing against that signature failed. Changing reduction geometry changes FP32 rounding and hard decisions near ties. With the same tuned schedule, private and shared scratch matched first-step ID digests, rounds and predictions. The shared arm passed 72 eager comparisons across 9,216,000 assignments with zero errors. No run required delayed expert scale repairs.

On the [36 trained-layer comparisons](quality.json) against FP64 transport, mean retained mass was 89.891%, 89.916% and 89.898% for uniform, ragged and image-like layouts. Respectively 0.007%, 0.009% and 0.020% of choices changed relative to the untuned transport. All mass and tail gates passed. Scores were resegmented from a trained text model. These results do not establish convergence on naturally packed inputs.

[Step summary](steps.csv) · [Raw samples and signatures](measurements.json.gz) · [Memory ledger](ledger.csv) · [Route checks](route_checks.csv)

## Reproduction

```bash
export PYTHONPATH="$PWD" RTX_ROUTING_HARD_CACHE_ENTRIES=32
export PYTORCH_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m benchmarks.benchmark_packed_profiles "$CACHE"
python -m benchmarks.benchmark_packed_profiles "$CACHE" --reverse --stress
python -m benchmarks.audit_pooled_routing "$FIXTURE" quality.json --schedule 256 8
python -m pytest -q tests/test_packed_profiles.py tests/test_pooled_routing.py \
  tests/test_mxfp8_flash_attention.py tests/test_optimizer_prenorm.py \
  tests/test_mxfp8_cute.py tests/test_mxfp8_self_attention.py tests/test_mxfp8_cross_attention.py
```

Use [the earlier replay instructions](../pooled/README.md) for the checkpoint and score fixture. Add `--single-attention` to the alternating workload and `--profile-cache "$CACHE"` to apply calibration. Generate the private reference signature separately for each numerical schedule. The restored data, raw scores and checkpoint remain local.
