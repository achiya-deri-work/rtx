# E32 decoder after tuning QKV, output and shared SiTU

**Scope.** Attention is causal. The MoE balances over the flattened batch, including later positions. Validation measures next-byte prediction with that information available. [Routing audit and E32 prefix checks](profile/README.md)

**The six-block NVFP4 decoder gained 3.06% at 4K and 3.00% at 8K on full AdamW steps.** This comparison holds [registered routed backward](../registered/README.md), the routed front end and the optimizer fixed. All eight groups improved. The 524-step histories of training loss, accuracy and gradient norm were identical. At steps 12, 140, 268, 396 and 524 both schedules matched held-out metrics, weights, optimizer state, published summaries and RNG. At 4K the change in setup peak was +3 MiB, at 8K it was −10 MiB.

| Tokens and raw pair | Forward ms | Backward ms | Optimizer ms | Full step ms | Weakest group |
|---|---:|---:|---:|---:|---:|
| [4,096](stackprioradamw0.json) | 3.279 → 3.256 | 3.943 → 3.710 | 1.516 → 1.517 | 8.758 → 8.498 | 1.030× |
| [8,192](stackprioradamw1.json) | 5.332 → 5.318 | 6.760 → 6.368 | 1.495 → 1.491 | 13.596 → 13.202 | 1.029× |

Sampled backward time fell by 233 and 392 µs respectively. Forward changed little. The shared SiTU candidates vary only backward work. Direct projections save the same BF16 references throughout and choose forward and backward separately. There is no trade of extra forward preparation for unrelated gradient speed.

## Comparison with full MXFP8

| Optimizer and tokens | MX → NV step ms | MX → NV k tokens/s | Paired | NV − MX loss | NV − MX accuracy, pp | MX → NV setup peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| [AdamW 4K](stackmxadamw0.json) | 9.083 → 8.477 | 451 → 483 | 1.072× | −0.00341 | +0.253 | 1421 → 1251 |
| [AdamW 8K](stackmxadamw1.json) | 14.399 → 13.191 | 569 → 621 | 1.090× | −0.00047 | −0.053 | 2078 → 1747 |
| [Muon 4K](stackmxmuon0.json) | 12.360 → 11.693 | 331 → 350 | 1.057× | +0.01896 | −0.484 | 1173 → 1016 |
| [Muon 8K](stackmxmuon1.json) | 17.457 → 16.267 | 469 → 504 | 1.074× | +0.02133 | −0.571 | 1834 → 1498 |

All 16 timing groups favored NVFP4. The two AdamW comparisons reproduce the exact same NVFP4 history on each board. Muon has a clear validation deficit at matched steps in this run. No optimizer settings changed. The BF16 gate and up saves in MXFP8 describe retained state. All four backward products per expert use MXFP8. Both sides have BF16 model parameters, FP32 master weights and FP32 routing affinity, with BF16 attention and a tied BF16 vocabulary head.

## Independent compiled replays

| Component | 4K F / B / joint | 8K F / B / joint |
|---|---:|---:|
| QKV | 1.573 / 1.315 / 1.383 | 1.651 / 1.462 / 1.507 |
| O | 1.299 / 1.410 / 1.369 | 1.518 / 2.064 / 1.919 |
| Shared SiTU | 1.146 / 1.003 / 1.044 | 1.313 / 1.011 / 1.097 |

The [4K graphs](layers0.json) and [8K graphs](layers1.json) use new inputs, fullgraph compilation and 12 forward-backward pairs per sample. Each arm checks outputs and gradients against a float reference. Check the weakest group in the CSV. QKV passes both goals and O misses only at 4K forward. Shared H512 SiTU backward ties MXFP8 despite the improvement over the prior NVFP4 plan. At 8K it takes 115 µs, about 29 µs above the 1.35× goal. This additional dense shape does not replace a row in the original 30-shape scorecard.

The [4K projection trials](stack0.trials.json) and [8K projection trials](stack1.trials.json) keep all screens. One 4K QKV joint confirmation was timing-ineligible and retried with the same configuration. Both cards restored all NVFP4 projection selections with zero new trials. The 4K output uses the cooperative grid and 8K uses persistent ping-pong.

The following reproduces the projection policy with an existing BF16 parameter and calibration input. Tune once per flattened row count before compiling. The study used the same functional tuner and installed its result into the decoder.

```python
import rtx
from rtx.experimental_eden_layers import EdenProjection

layer = EdenProjection(weight, gradient_policy="direct", pipeline_search=True, prepack=False)
policy = rtx.AutotunePolicy.preset("quick", max_trials=16, max_seconds=90)
layer.autotune_(x, tuning_policy=policy, output_dir=cache)
```


## Protocol

Use the [parent training protocol](../README.md) with TinyStories next-byte prediction, 49,106,700 parameters, six D512 blocks, eight 64-wide heads, 32 H128 experts, top four and a shared H512 SiTU. Both formats use causal BF16 attention, QK RMSNorm, FP32 rotary tables, live balanced routing, clipping and the same optimizer per pair. MXFP8 covers all QKV, output, shared and routed products in both directions. NVFP4 uses current optimizer-published routed maxima and square packing during forward. The routed weights remain BF16 until packed. These are separate from the fresh-scan scorecard and the directional optimizer-prepared recipe.

The [4K](stack0.json) and [8K](stack1.json) screens used Torch 2.15 cu132 on HOME RTX 5090 GPUs 0 and 1 respectively. Each precision got eight forward and eight backward proposals for each projection, plus three shared-expert candidates. NVFP4 used the RTX phase tuner with a joint check and a cache replay. MXFP8 used separate graph timings for configuration and raster choices with a fixed forward during the backward search. The MXFP8 and shared SiTU screens require exact agreement with their own controls and 1.5% measured savings to switch. The NVFP4 tuner uses its own eligibility and confirmation checks. Raw screen times across these different harnesses are unsuitable for precision speed ratios. The fixed routed plans come from the preceding studies. Selection reused existing kernels and did not repeat the full routed search.

For the full decoder each sample averages 32 consecutive updates. Measurements alternate ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. Order reverses across boards. NVFP4 goes first for the 4K AdamW precision comparison and second at 8K. At 12 warmup steps both arms have compiled and captured a full CUDA Graph. Validation and setup are excluded from training throughput. Phase samples measure only the final step in each block. Medians need not add up. Speed is the reciprocal median of four group latency ratios. Setup peaks measure incremental PyTorch allocation during initialization, compilation and warmup above memory already occupied. Each shape ran on one board with seed 731. Avoid cross-board attribution or long-run convergence conclusions from these short checks.

[All phase medians, p95 and p99, setup, memory and validation](updates.csv) · [Compiled layer timings](layers.csv). Tail estimates describe 16 sample averages per arm. Rebuild the tables from these records with `python -m benchmarks.report_e32_stack docs/nvfp4_goal/quant_prep/e32_decoder/stack`.

## Live reproduction

From the repo root, use the local byte shard and C++ toolchain described in the parent study. Set GPU 0 for 4K and 1 for 8K. Use a fresh directory. The two processes can run independently.

```bash
out=$(mktemp -d)
export PYTHONPATH="$PWD" OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for gpu in 0 1; do
    export CUDA_VISIBLE_DEVICES="$gpu"
    tokens=$((4096 * (gpu+1)))
    order=()
    opposite=(--reverse)
    if (( gpu )); then order=(--reverse); opposite=(); fi
    screen="$out/stack$gpu.json"
    python -P -m benchmarks.tune_e32_stack "$tokens" "$screen" "${order[@]}"
    run=(python -P -m benchmarks.compare_situ_e32_decoder --registered --tokens "$tokens" --stack "$screen")
    "${run[@]}" "$out/stackprioradamw$gpu.json" --control prior "${order[@]}"
    "${run[@]}" "$out/stackmxadamw$gpu.json" --control mx "${opposite[@]}"
    "${run[@]}" "$out/stackmxmuon$gpu.json" --control mx --opt muon "${order[@]}"
    python -P -m benchmarks.verify_e32_stack "$screen" "$out/layers$gpu.json" "${order[@]}"
done
python -P -m benchmarks.report_e32_stack "$out"
```
