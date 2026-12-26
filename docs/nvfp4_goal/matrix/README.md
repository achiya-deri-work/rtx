# Five-model matched training study

[Interactive curves](index.html) · [Run progress](status.csv) · [Paired seeds](pairs.csv) · [Complete three-seed comparisons](summary.csv)

All 90 runs completed, totaling 54,000 optimizer steps. The matrix covers five byte-level causal decoders × AdamW and Muon + AdamW × BF16, MXFP8 and NVFP4 × seeds 711–713. Each endpoint has 600 optimizer steps. The [32M study](../stack/README.md) contributes its twelve existing RMSNorm low-precision runs. The [82M study](../stabilization/README.md) contributes all eighteen RMSNorm controls. Only compare rows passing the current audit. Neither synthetic probes nor short full-depth checks contribute endpoints.

| Model | Total / active M | D | Depth | Heads × channels | Dense H or experts × H | Shared H | Batch × 512 | Slots per expert |
|---|---:|---:|---:|---|---|---:|---:|---:|
| dense32 | 32.07 / 32.07 | 768 | 6 | 12 × 64 | 1280 | — | 16 | — |
| dense1024 | 96.77 / 96.77 | 1024 | 8 | 8 × 128 | 2560 | — | 16 | — |
| moe82 | 81.92 / 32.38 | 768 | 6 | 12 × 64 | 32 × 128 | 768 | 16 | 1024 |
| moe307 | 307.36 / 43.12 | 768 | 8 | 12 × 64 | 60 × 256 | 256 | 15 | 512 |
| moe1b | 1004.67 / 98.70 | 1024 | 12 | 8 × 128 | 100 × 256 | 256 | 25 | 512 |

The counts include the tied embedding once. Active parameters count every parameter except the unselected expert matrices for one token. Each MoE selects four experts per token, with one full, perfectly balanced local pool per layer. The router can couple positions across that pool. This is a training and quantization experiment. It does not qualify autoregressive decoding. The 307M model includes a dense shared path. It differs from the older 303M benchmark.

## Findings at step 600

All 15 Muon pairs had higher NVFP4 validation loss and lower accuracy than MXFP8. Even with a common BF16 readout, all 15 still had higher loss. Muon still gave the best absolute mean loss on every model under each precision. With AdamW, NVFP4 loss rose in 7 of 15 pairs and accuracy fell in 10 of 15. The five models share a dataset and seed choices. Treat these counts as descriptive.

| Model | AdamW loss gap | AdamW speed | Muon loss gap | Muon speed |
|---|---:|---:|---:|---:|
| 32M dense | +0.01031 | 1.082× | +0.02358 | 1.131× |
| 96.8M dense | −0.00305 | 1.303× | +0.02055 | 1.154× |
| 81.9M sparse | +0.00078 | 1.119× | +0.01704 | 1.065× |
| 307M sparse | +0.00777 | 1.040× | +0.01543 | 1.023× |
| 1.005B sparse | −0.00053 | 1.065× | +0.01218 | 1.037× |

Loss is NVFP4 minus MXFP8 in nats per held-out byte. Speed is MXFP8 training time divided by NVFP4 training time at the same work. The archived 32M and 81.9M cohorts are descriptive. Among the six new model and optimizer combinations, only AdamW on the 96.8M and 1.005B models passed both margins. These are short learning curves. Longer training may change the relative gaps.

## Controls

Match initialization, ordered byte targets, step budget and held-out windows **within** each model. Counts vary across models to give exact multiples of 128 slots without dummy tokens. All inputs come from the existing TinyStories byte cache. Training uses the prefix, validation the final sixteen disjoint batches every 100 steps. No dropout. Each arm uses RMS prenorm, QK normalization, RoPE, causal BF16 attention, no sinks and post-sublayer normalization. Use FP32 masters with BF16 leaves, learning rate 0.0003, global gradient clipping at 1 and weight decay 0.1. AdamW betas are 0.9 and 0.95. Muon uses separate logical Q, K, V, O, gate, up and down matrices including each expert, five Newton–Schulz iterations, momentum 0.95, Nesterov and AdamW RMS matching. The embedding, router and norms stay on AdamW.

All precision changes cover projections, shared and routed SiTU together. NVFP4 uses the fixed projection recipe, dynamic SiTU scales, MS-EDEN and RHT16. The square-weight policy is restricted to H128 routed experts. H256 routed experts use the existing row-scaled path. MXFP8 is the full MXFP8 training control. Only the evaluation readout switches to common BF16. Check paired initial common readouts exactly and require all reported losses and norms to be finite.

## Decision rule registered before new candidate runs

For each new model and optimizer, complete three BF16 and three MXFP8 controls before the 600-step NVFP4 arm. Save the sample standard deviations of the three endpoint MXFP8 held-out losses and accuracies as the two resolution margins. Check both paired differences at equal tokens. The upper one-sided 95% Student-t limit for NVFP4 minus MXFP8 loss must be below its margin. The lower accuracy limit must exceed the negative accuracy margin. For three seeds the multiplier on the standard error is 2.919986. These data-dependent thresholds are exploratory and can be noisy. Report the two archived cohorts as descriptive in this pooled study. The 32M study retains its original separate decision rule.

Measure steady training intervals after step 100, excluding compilation and validation. Compare learning at equal measured training time starting at step 100 by interpolating each curve to the shorter of the two durations from steps 101–600. No extrapolation. Report that estimate separately from actual 600-step validation. Record peak allocated memory and training throughput on the same device within each new optimizer comparison. The paired kernel scorecard remains the speed gate.

## 96.8M dense results

All 18 runs finished. Each row averages three paired seeds at 4,915,200 training targets. Speed is the mean of paired MXFP8 to NVFP4 training durations for steps 101–600. These sequential runs include the optimizer. The interleaved layer benchmarks remain the test for forward and backward speed.

| Optimizer | BF16 loss | MXFP8 loss | NVFP4 loss | Accuracy change vs MXFP8, points | Speed vs MXFP8 | Peak GiB MXFP8 → NVFP4 | Quality check |
|---|---:|---:|---:|---:|---:|---:|---|
| AdamW | 1.03544 | 1.04132 | 1.03828 | −0.019 | 1.303× | 4.45 → 3.98 | Within both margins |
| Muon | 0.86273 | 0.86191 | 0.88246 | −0.687 | 1.154× | 4.09 → 3.62 | Missed both margins |

AdamW's one-sided bounds were −0.00173 nats and −0.119 points against limits of +0.00686 and −0.178. Muon still achieved the lowest absolute loss under each precision. Its NVFP4 penalty was +0.02055 nats. Switching both evaluation paths to BF16 retained +0.01755 nats, about 85% of the penalty. This points to a training effect. The joint intervention cannot identify which layer or gradient estimator caused it.

## 307M routed results

All 18 runs finished at 4,608,000 targets. Each pair used identical initialization and data. Each of the 60 experts processes 512 assignments in each layer. The shared SiTU and each routed SiTU have hidden width 256.

| Optimizer | BF16 loss | MXFP8 loss | NVFP4 loss | Accuracy change vs MXFP8, points | Speed vs MXFP8 | Peak GiB MXFP8 → NVFP4 | Quality check |
|---|---:|---:|---:|---:|---:|---:|---|
| AdamW | 0.93311 | 0.93144 | 0.93921 | −0.279 | 1.040× | 8.00 → 7.30 | Missed both margins |
| Muon | 0.83133 | 0.83207 | 0.84749 | −0.476 | 1.023× | 6.84 → 6.15 | Missed both margins |

AdamW loss changes were +0.00931, +0.02137 and −0.00737. At equal measured time the mean changed sign to −0.00433, based on linear interpolation over a steep segment. The Muon gap persisted across seeds (+0.01292, +0.02145, +0.01190), at equal measured time (+0.00962) and on a common BF16 readout (+0.01313). This study cannot assign the modest speed gain to a particular operation. The [separate derivative experiment](../gradient_split/README.md) isolates local gradient paths on a smaller dense model.

## 1.005B sparse results

Each run uses 7,680,000 training targets. The 12-layer model activates 98.70M parameters per token and selects four of 100 width-256 experts. Accuracy changes are percentage points at equal targets. Speed covers training after the first 100 steps and includes the optimizer.

| Optimizer | BF16 loss | MXFP8 loss | NVFP4 loss | Accuracy change vs MXFP8 | Speed vs MXFP8 | Peak GiB MXFP8 → NVFP4 | Quality check |
|---|---:|---:|---:|---:|---:|---:|---|
| AdamW | 0.89959 | 0.90088 | 0.90034 | +0.081 | 1.065× | 25.26 → 23.49 | Within both margins |
| Muon | 0.75575 | 0.75827 | 0.77045 | −0.339 | 1.037× | 21.52 → 19.76 | Missed both margins |

The AdamW loss changes were −0.00102, −0.00394 and +0.00336. The upper loss bound was +0.00566 against +0.00621 allowed. The lower accuracy bound was −0.174 points against −0.252 allowed. Native validation loss fell by about 0.14 in the final 100 steps in both arms. Linear interpolation over that interval gives a much larger NVFP4 advantage at matched time (−0.04225) than the observed matched-step difference (−0.00053). The study ends while the model is still learning rapidly.

The Muon loss changes were +0.01567, +0.00814 and +0.01273. The common BF16 readout retained +0.01058 nats of the +0.01218 gap. MXFP8 and NVFP4 reached 62.2k and 64.5k training tokens/s, respectively. The matched-time endpoint favored NVFP4 by 0.01003 via interpolation. Integrating over the shared training time favored MXFP8 by 0.01639. The result depends on where the comparison stops.

## Twelve-layer routing cache

Each router owns a hard-routing plan keyed in part by module identity and CUDA stream. Cycling through 12 layers with an eight-entry cache evicted the first four plans before their next use. Inductor emitted three routing wrappers repeatedly, with identical code apart from the AOT ID. The first AdamW smoke run took over four minutes to reach the initial readout. We stopped only the two exploratory BF16 checks and retained the [original partial record](smoke-cache8/moe1b/adamw/bf16-711.json). No measured training run was interrupted.

For the 1B model the launcher sets `RTX_ROUTING_HARD_CACHE_ENTRIES=12` in the worker process when neither routing entry limit is explicitly set. The library default stays at eight. The [new AdamW check](smoke/moe1b/adamw/bf16-711.json) matched the previous initialization and initial readout exactly. Both BF16 workers completed the full two-step check in about 38 seconds including startup. Compiler caches had already warmed. This is a residency fix, so the change in startup time cannot be used as a kernel speedup.

The [six full-depth smoke checks](smoke/moe1b/) all finished two real steps with the corrected cache. Peak allocated memory in GiB was 25.95 / 25.20 / 23.41 for AdamW and 22.22 / 21.45 / 19.68 for Muon in BF16 / MXFP8 / NVFP4 order. These short checks establish feasibility on a 32 GiB board. Use the full study for sustained memory, learning and speed comparisons.

## Sensitivity to the last readout

In all nine 82M AdamW controls, including BF16, native validation loss increased from step 500 to 600 on the same held-out windows. The NVFP4 runs reached 600 in the time MXFP8 took to reach roughly 545. That puts the faster run farther up the final rise. The last matched-time comparison alone therefore gives a misleading impression of the earlier trajectory.

The [sensitivity table](time_sensitivity.csv) adds a descriptive calculation. Each cell below is the mean of three paired NVFP4 minus MXFP8 native loss gaps. Negative favors NVFP4. The interval starts at step 100 for both arms. Integrate the piecewise linear curves across the shared time range using every readout from either arm as a knot, then divide by the duration. The step calculation uses the same method over steps 100–600. Neither calculation alters the registered endpoint checks. The historical arms were timed in separate training runs and timing differences can include hardware effects.

| Archived cohort | Step 600 | Mean over steps | Last equal time | Mean over time |
|---|---:|---:|---:|---:|
| 32M AdamW | +0.01031 | +0.01000 | +0.01756 | −0.00187 |
| 32M Muon | +0.02358 | +0.04838 | +0.03180 | +0.02428 |
| 82M AdamW | +0.00078 | +0.00269 | +0.01102 | −0.02408 |
| 82M Muon | +0.01704 | +0.04420 | +0.02217 | +0.03391 |

## Reproduction

To audit the archived runs, use the [pre-panel source copy](../qkv_source/README.md#reproduction) and point the report at the absolute path of this directory. The H256 panel changes alter the recipe fingerprint.

Run each optimizer on its own GPU with an idle device, a fresh sibling output directory under the goal folder and the original archived cohorts alongside it. Each worker checks the recorded control results. An incomplete or incompatible record requires inspection before reuse.

```bash
root=docs/nvfp4_goal/matrix
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.run_eden_matrix "$root" adamw dense32 moe82 dense1024 moe307 moe1b
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.run_eden_matrix "$root" muon dense32 moe82 dense1024 moe307 moe1b
python -m benchmarks.report_eden_matrix "$root" --follow
python -m benchmarks.plot_eden_matrix "$root" --follow
python -m benchmarks.eden_time_sensitivity "$root"
```

Start each worker and each follower in its own shell with the same root. The HTML page reads local results and refreshes as the plot follower updates it. Run the last command for a snapshot of complete paired triplets. Use `--smoke` on the training launcher for a separate two-step full-depth check before large runs.
