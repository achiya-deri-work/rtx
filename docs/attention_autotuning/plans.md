# Choosing an attention plan

Start with ordinary dispatch. For repeated training on the same GPU, calibrate once on a few representative packs, then reuse the winner across layers. See the [causal and bidirectional results](coverage.md) for D64 and D128, MHA and GQA, training and forward-only execution. The [original review](README.md) describes the earlier two-schedule experiment.

## Packed self-attention with your own projections

Use this path with post-RoPE BF16 Q/K/V and the standard
score scale. For example, take 4,096 tokens in four slots with a maximum
of 2,048 per sequence. Create the plan eagerly with gradients enabled
before compilation or graph capture.

```python
import rtx
from rtx.autotune import tune_mxfp8_flash_attention

opts = dict(cu_seqlens_q=cu, max_seqlen_q=2048, causal=True)
packs = [[1024] * 4, [0, 1536, 512, 2048]]
plan = tune_mxfp8_flash_attention(q, k, v, **opts, workload_samples=packs)
y = rtx.mxfp8_flash_attention(q, k, v, **opts, plan=plan)
```

The default quick search allows eight schedules including native CuTe.
Challengers include CuTe variants with different packing,
traversal, staging and compiler settings. The tuner checks the output
and Q/K/V gradients and times forward and backward together. All trials
keep the same numerical policy. The original 8:8 and 8:2 self-attention
layouts can also try Triton. For 8:8 and 8:2 independent packs, Triton
is the baseline and CuTe must earn promotion. For cross-attention pass `cu_seqlens_k` and
`max_seqlen_k` to both calls. Each sample is then a pair of host vectors
`(query_lengths, memory_lengths)` with matching slot counts. The tuner
keeps aligned pairs together, including repeats and empty slots.

Each sample must match the number of slots and total tokens exactly.
Repeat a sample to increase its weight. Reordering whole samples reuses
the cache. Changing lengths within a sample, frequency, tensor layout,
precision policy, device class, code revision or tuning budget can change
the key. Without samples the tuner uses live offsets for a transient
search. `cache_only=True` returns the layout default on a miss. The
plan checks tensor geometry, device, strides, mask, bound and gradient
requirements. Offset values may change between calls.

Under the reuse policy with at most eight trials the raw tuner stops
after two consecutive measured challengers fail the promotion rule.
For causal D128 with a multiple of four queries per KV head, it tries
grouped backward early, before that stopping rule can skip it.
Each search uses one CUDA stream and separate graph memory pools for
the baseline and challenger. Later trials reuse those pools once the
previous graphs finish. Allow room for two graphs plus warmup buffers.
An in-process hint from a similar profile changes trial order only.
The hinted schedule still has to qualify on the new samples. To spend
more time on a profile, use a larger budget or `cache_behavior="refine"`.
With a custom score scale omit `plan` and use 8:8 or 8:2 heads.

Set `RTX_MXFP8_CUTE_CACHE_DIR` to a trusted private directory to reuse
compiled CuTe objects across processes. The directory holds executable
code. The opt-in object cache is separate from the profile and
winner JSON selected by `autotune_cache_dir`. See the [setup costs and
cross-attention measurements](../transformer_stack/cute_packed.md)
and [earlier calibration checks](cute_training.md).

## Packed MXFP8 training

When only the sequence count varies, [reuse a fixed offset buffer](../transformer_stack/attention_scratch.md).
With fixed token count and maximum length, trailing empty slots let a single
CUDA graph serve several packs. Profile the tradeoff on the intended model.
The [packed Imagenette classifier](../transformer_stack/packed_imagenette.md)
shows how to stage per-image positions, pooling weights and labels with those offsets.

Use length lists already available in the CPU packer. This example has 16 slots, 16,384 tokens, a 2,048 upper bound and three distinct samples. Supply BF16 `x` of shape `[16384, 512]`, FP32 `sin` and `cos` of shape `[16384, 32]` and CUDA int32 prefix sums `cu`. Match the gradient requirements of the training step.

```python
import torch
import rtx

layer = rtx.MXFP8Attention(512, device="cuda", autotune="balanced")
batch = dict(sin=sin, cos=cos, cu_seqlens=cu, max_seqlen=2048)
images = (1936, 256, 1600, 400, 1936, 1024, 784, 256) * 2
tails = (513, 1025, 2047, 511) * 4
sparse = (0, 2048, 0, 2048, 257, 1791, 1792, 256) * 2
layer.autotune_(x, **batch, workload_samples=[images, tails, sparse])
compiled = torch.compile(layer, fullgraph=True, dynamic=False)
y = compiled(x, **batch)
```

* Without an explicit plan, `autotune="off"` (default) and the functional `rtx.mxfp8_attention` use the default plan for the head layout. With `"balanced"`, the first eager call on an unseen bucket can tune on that call alone. Warm all balanced buckets before compilation or CUDA graph capture. With `"cache"`, warm from disk outside capture. An unseen bucket falls back to the original plan without searching.
* For [projection checkpointing](../flash_attention.md#saved-state-and-tuning), pass the same `checkpoint_norm` and pre-normalization input to `autotune_` and forward. The search includes normalization and its requested parameter gradients. It distinguishes norm classes, epsilon, parameter dtypes and gradient masks. The caller chooses whether to checkpoint.
* Explicit `workload_samples` replace the current offsets for calibration. Repeat a sample to give it more weight. Each list must have one integer per slot, including empty slots, within the declared bound. Its token sum must be positive, fit the input and stay in the same bucket. Shorter examples use prefixes of the provided activations and RoPE tables. The timing study changes boundaries on synthetic tensors. For model accuracy, evaluate real examples with their own positions.
* The selector uses host metadata. It never reads live CUDA offsets back. The [bucket](../../rtx/_qk_mxfp8_schedule.py) rounds total tokens up by 256 below 4,096 and 1,024 thereafter. It rounds bounds up by 256 and separates the 1,024 threshold. Proven uniform packs keep exact geometry. The default uniform shortcut requires `T == B * max_seqlen`, a multiple of four slots and a bound divisible by 64. The local dK/dV schedule can also prove uniformity for other slot counts because it groups two sequences for even batches and one for odd batches. The launch always uses actual tensor extents and bounds. A shared plan does not make compiled graph shapes dynamic.
* The [module](../../rtx/self_attention.py) retains up to 64 plans. Compatible layers share persistent winners through the RTX cache or `autotune_cache_dir`. Device, source, software, geometry, mask, requested gradients, layer options and timing budget distinguish searches. Length lists are saved with the timing evidence. A different explicit profile replaces the winner for the bucket after a successful search. Ordinary calls can reuse the most recent compatible winner without a profile. Use different cache directories to keep distinct distributions separate.

### CuTe plans for projected self-attention and cross-attention

The projected tuner can select [CuTe training plans](../transformer_stack/projected_cute.md)
for normalized Q/K, fixed compact RoPE tables or no RoPE, output-based
prologue backward and BF16 output-projection backward. Both masks support
4, 8, 12, 16, 24 or 32 query heads, any positive KV divisor and head dimensions 64 or 128.
The plan named `cute` respects the configured QKV projection layout.
With automatic projection selection, `combined_cute` also tries one
joint QKV linear for self-attention or a joint KV linear for cross-attention.
Causal packs can try a second query traversal. Bidirectional D64 cross-attention
can also try 64-row query tiles to improve occupancy on ragged packs. These trials
share the existing search budget. No calibration changes the projection
precision or enables gain correction.

When the selected panel uses CuTe, [mainloop tuning](../../rtx/autotune/attention_core.py)
can vary forward and backward independently. It normally reserves one third
of the trial count for this step. The panel, projection and mainloop searches
share the same deadline. Custom budgets below six trials with MXFP8 projections
or four with BF16 projections keep the earlier search. The default off path
does no searching.

* Forward can vary query rows per CTA, warp count, pipeline depth, value
  loading, traversal and persistent grid-stride scheduling. Forward KV tiles
  stay at 64 tokens. Persistent CTAs drain outstanding copies and synchronize
  before starting the next panel.
* Backward can compare 64- and 128-token KV tiles, warp allocation, reloads,
  statistics prefetch and sequence traversal. Grouping two or four query heads
  in a CTA requires that they share one KV head. Short causal packs that already
  write dK/dV directly keep that ownership. dQ still accumulates in FP32.
* Compiler choices include optimization levels and register limits. See the
  [schedule tables](../../rtx/_mxfp8_cute.py) for the exact definitions.
  In projected plan names, `fwd0` or `bwd0` inherits that component from the
  selected panel. The persisted trial records include the explicit overrides.

The tuner checks the complete projected step including requested gradients.
A candidate must finish every distinct pack, save more than 2% of weighted
time (or the configured margin if larger), improve all four timing groups by
more than 1%, and avoid any pack regression above 3%. A combined forward and
backward choice must pass the same comparison. [RTX 5090 results](../model_autotune.md#cute-attention-core-search)
include packed images, causal GQA, and the original 12-head encoder.

Trainable position tables,
unnormalized Q/K, input-based prologue backward, square or corrected O
and MXFP8 projection backward remain specific to 8:8 and 8:2.
With row-scaled MXFP8 O, CuTe plans can decode tiles directly. When the
output weight needs a gradient, the tuner can also try restoring O once
if the extra scratch budget covers two bytes per element at bucket
capacity, including every query head. The [training memory study](../transformer_stack/training_memory.md)
shows how to select a whole training configuration against a device budget.
For the other head layouts, the seed is already CuTe. Refresh the tuning
cache by calibrating with the updated code. Pass `compile_options={}` to
calibrate the same full-graph training path used for compiled deployment.

### Projected cross-attention

[MXFP8Attention with memory](../flash_attention.md#projected-cross-attention) uses the
same search budget, gradient checks and promotion thresholds. Pass host
pairs such as `workload_samples=[([512, 1024], [768, 128]), ([768, 768], [448, 448])]`
to `cross.autotune_(x, memory, **inputs, workload_samples=...)`. Each side
must fit its own example tensor, slot count, bound and bucket. The cache
keeps query and memory geometry together and separates these plans from
self-attention. The offset-free backward path requires equal bounds and
full capacity on both sides. The tuner budgets GQA partials by memory
capacity and decoded output scratch by query capacity.

### Share a plan between the function and module

Use the same arguments as `rtx.mxfp8_attention` to tune with explicit
weights before compilation. Each plan describes one packed geometry
bucket and contains only host metadata. The name identifies the selected
schedule. With the layer and tensors above, the following calls share a
plan.

```python
from rtx.autotune import tune_mxfp8_attention

weights = (layer.q_proj.weight, layer.k_proj.weight,
           layer.v_proj.weight, layer.out_proj.weight)
opts = dict(head_dim=layer.head_dim, qk_weight=layer.qk_weight,
            log_gain=layer.log_gain, causal=layer.causal,
            config=layer.config, eps=layer.eps, **batch)
plan = tune_mxfp8_attention(x, *weights, **opts,
                            workload_samples=[images, tails, sparse])
y = rtx.mxfp8_attention(x, *weights, **opts, plan=plan)
z = layer(x, **batch, plan=plan)
```

For cross-attention include `memory`, `cu_seqlens_k`, `max_seqlen_k`
and any separate `sin_k`, `cos_k` in the options. Supply pairs of length
lists. To go in the other direction, `layer.plan_for(x, **batch)`
returns a locally warmed plan or `None` without searching or reading disk.
The compatibility functions and classes for self- and cross-attention also
accept `plan=`. An explicit plan takes precedence for that call and leaves
module state untouched. `cache_only=True` on the tuner loads a matching
disk winner or returns the default plan.

Match device, Q and memory buckets, widths, head grouping, mask, epsilon,
requested gradients, projection weight ties, position tables, residual
aliasing and configuration, including saved state and scratch budget.
The D64 bidirectional tuner separates KV bounds below 2,048 from the
2,048 local-gradient threshold. Incompatible plans raise before execution.
Projection checkpointing remains a module option. A plan calibrated with
a checkpoint norm requires that norm contract on replay. The separate
`rtx.mxfp8_flash_attention` function accepts post-projection tensors and
uses its own fixed schedule.

### Calibrate with Inductor

The default search times warmed eager CUDA graphs. When training a
compiled model, projection fusion can change the winner. For explicit
calibration pass `compile_options={}` to `tune_mxfp8_attention` or
`layer.autotune_` for static fullgraph Inductor defaults. Alternatively,
supply the same scalar Inductor options used for the model.

```python
policy = rtx.AutotunePolicy.preset("quick", max_seconds=90)
layer.autotune_(x, **batch, workload_samples=[images, tails, sparse],
                tuning_policy=policy, compile_options={"max_autotune": True})
plan = layer.plan_for(x, **batch)
```

Compilation counts toward the soft budget. Allow time for every pack,
especially with a cold compiler cache. The tuner handles capture itself,
so leave `triton.cudagraphs` disabled. Compiled and eager searches have
distinct persistent keys. Match policy, options and cache directory when
reloading. The module uses its last warmed plan for that bucket. Compilation
covers the projected sublayer and its requested gradients. Surrounding
model operations may affect fusion and timing.
[RTX 5090 calibration and held-out packs](../transformer_stack/projected_plans.md)

## Direct BF16, sinks, native MXFP8 Q/K and inference

Prepare an immutable plan for ordinary BF16 Q, K and V outside compilation. Use the same options when calling attention. This also works for dense inputs and separate Q/K lengths. Omit `workload_samples` for dense inputs. For packed self-attention, supply length vectors. For packed cross-attention, give a pair of vectors per example. Each side keeps its own exact input token total, slot count and bound.

```python
from rtx.autotune import tune_flash_attention

options = dict(causal=True)
plan = tune_flash_attention(q, k, v, **options)
y = rtx.flash_attention(q, k, v, **options, plan=plan)

with torch.no_grad():
    options = dict(causal=False, inference_precision="mxfp8")
    plan = tune_flash_attention(q, k, v, **options)
    y = rtx.flash_attention(q, k, v, **options, plan=plan)
```

For example, with 768 query tokens and 1,024 KV tokens across three slots, use the following calibration. Both sides can have empty slots. Keep the actual CUDA offsets valid on every replay.

```python
options = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
               max_seqlen_q=512, max_seqlen_k=512, causal=True)
packs = [((0, 256, 512), (130, 382, 512)), ((511, 257, 0), (255, 257, 512))]
plan = tune_flash_attention(q, k, v, **options, workload_samples=packs)
y = rtx.flash_attention(q, k, v, **options, plan=plan)
```

The [direct tuner](../../rtx/autotune/flash_attention.py) checks logical shapes, strides, device, gradient requirements, precision, mask, sink mode, scale, bounds and determinism. Use `cache_only=True` for lookup with default fallback. The PyTorch provider keeps its own dispatch.

| Path | Choices |
|---|---|
| BF16 | Forward tiles 64×64 and 128×64, plus 64×128 at D64. With nondeterministic training and both bounds at least 512, compare four-warp 32×64 backward and, at D64, 32×128 TMA backward alone or with 64×64 forward. |
| BF16 with sinks | Pass the same `sink_logit=0.` or per-query tensor to tuning and execution. The tuner varies forward tiles and backward query rows and checks requested sink gradients. |
| Row-scaled MXFP8 Q/K | Pass the Q/K prologue outputs directly with BF16 V. The search compares generic forward and gradient tiles with current dispatch. Packed causal 8:2 GQA128 training with 1–64 slots and both bounds in 1–8,192 also tries [interleaved backward](../transformer_stack/state_tuning.md) with three forward tiles. Preflight uses actual payload and scale strides in the cache key. Compile the producer and consumer together. |
| MXFP8 inference | Include KV packing. Vary query rows, staging and, for causal attention, the order of query tiles. |

## Selection and cost

1. The [plan list](../../rtx/_qk_mxfp8_schedule.py) compares a bounded set of alternatives within schedule 8. Bidirectional D64 training with KV bounds of at least 2,048 can finish dV and dK before dQ. With the default `qkv_projection="auto"`, normalized Q/K, output state and fixed position tables, the tuner can also try a combined QKV linear with shared dX. One extra [composed trial](../transformer_stack/composed.md) combines the local dK/dV order with eligible combined projections and a budgeted O restore. The quick portfolio also pairs a combined projection with long queries first for causal attention, or with a change to sequence grouping or traversal in bidirectional training. Eligible GQA partial buffers are tested within the first eight choices. The existing trial cap still applies. [Measurements and restrictions](../transformer_stack/attention.md). Backward can use device offsets for proven uniform packs, group one, two or four sequences, change dV order or change traversal. Forward varies query rows, D64 staging and causal query order. GQA can compare compact accumulation with separate FP32 partials when `MXFP8AttentionConfig(max_extra_scratch_bytes=...)` permits the extra KV buffers. The default allowance is zero. For [native MXFP8 output](../transformer_stack/native_output.md) with trainable output weights, the same allowance can admit a separate plan that restores O once for dW and delta. It needs two bytes per O element at bucket capacity. The partial KV and restore plans are mutually exclusive. Calibration temporarily holds two captured graphs plus example inputs. All plans preserve FP32 dQ, square scaling, projection precision and the chosen saved state.
2. The [shared selector](../../rtx/autotune/attention_plans.py) accepts `tuning_policy=rtx.AutotunePolicy(...)`. Its default is the quick preset with two calls per observation. The pass-specific trial cap includes the default, and the time budget is soft. A running compile or measurement may finish after the limit. It uses warmup, calls per sample, finalist margin and cache reuse or refinement. The fixed portfolio skips the generic predictor and bandit. A candidate must complete every sample to qualify.
3. Check the output and every requested gradient against default execution, rejecting nonfinite comparisons or relative L2 above 0.005. Time warmed CUDA graphs in four interleaved blocks with no deliberate pauses during search. Require more than 2% lower frequency-weighted median latency (or a higher configured margin), more than 1% weighted savings in each block and at most 3% regression on any example. Compare the complete operation including projections for the module. Selection preserves caller gradients and uses a private generator for upstream gradients.

## Initial RTX 5090 MHA64 study

Torch 2.15.0+cu132, synthetic BF16 inputs, bidirectional 8-head D64, 16,384 tokens. Times in microseconds are medians of warmed CUDA graph replays. Each replay includes the whole MXFP8 sublayer with input and parameter gradients. The speedup is the median paired ratio against the same RTX operation with the default plan. The compiled runs use fullgraph Inductor with static shapes.

| Workload | Invocation | Default µs | Selected µs | Speedup | Lowest block |
|---|---|---:|---:|---:|---:|
| 16 × 1,024, exact bound | Eager capture | 1,128.6 | 1,080.2 | 1.045× | 1.044× |
| 16 × 1,024, exact bound | Compiled capture | 1,113.9 | 1,061.9 | 1.049× | 1.046× |
| Mixed, bound 2,048 | Eager capture | 1,313.9 | 1,275.8 | 1.030× | 1.028× |
| Mixed, bound 2,048 | Compiled capture | 1,299.4 | 1,262.1 | 1.030× | 1.027× |

The uniform winner used offsets for backward. The mixed winner processed one sequence at a time. The mixed measurement used the shuffled image pack from the calibration set above. The largest relative L2 across these confirmations was below 0.00020. Direct BF16 training and MXFP8 inference on the tested image profile kept their defaults. See the [eager results and direct trials](selected.jsonl) and [compiled results](compiled.jsonl).

### When does calibration pay for itself?

After warming the default and with compiler caches populated, three searches in fresh winner directories gave the following medians. Peak incremental allocation during a normal eager step was 142 MiB. The last column estimates steps to break even for twelve matching layers sharing one search and eleven disk hits. It uses the difference in compiled median times above and assumes every step hits that bucket.

| Pack | Search | Disk hit | Search peak | Estimated steps |
|---|---:|---:|---:|---:|
| [Uniform](setup_uniform.json) | 598 ms | 0.73 ms | 192 MiB | ~970 |
| [Mixed](setup_mixed.json) | 1,559 ms | 0.80 ms | 224 MiB | ~3,510 |

All three mixed searches chose single-sequence grouping. Two uniform searches chose offsets and one changed dV order. The estimate assumes the confirmed offsets winner. Real amortization depends on the winner, number of layers, compiler cache and frequency of that bucket. Keep tuning off for a short run without a cached result.

### Does the actual pack need a runtime decision?

In a separate experiment, calibration on ordered images (twice), flat and skewed packs retained the default on both GPUs. A fresh winner directory took 5.54 s for MHA64 and 5.58 s for causal GQA128, including any JIT work. An encoder repeat took 2.34 s. Setup depends on compiler caches and GPU state.

| Held-out pack | Bidirectional MHA64 | Causal 8:2 GQA128 |
|---|---:|---:|
| Shuffled image sizes | 1.0324× | 0.9995× |
| Tail-heavy | 1.0210× | 1.0011× |
| Empty slots | 1.0307× | 1.0012× |

Each entry compares the strongest screened challenger against the calibrated default in a fresh spaced comparison. All six screens picked single-sequence grouping as the challenger. On the original calibration packs, the encoder challengers were within 0.8% of default. **Pack order matters.** A better sample mix recovered the gain on the shuffled images. One shared challenger covered all three held-out encoder cases, leaving little evidence for per-pack dispatch. The screen is finite and does not establish a global optimum. These are schedule comparisons on two 5090s, with no new FA2/FA4 comparison, model training or laptop measurement.

See [encoder](encoder_plans.json), [decoder](decoder_plans.json) and [encoder calibration repeat](encoder_confirm.json). The longer comparisons use four observations per arm per block, four replays per observation, and the order `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four seconds between blocks.

## Reproduce

Run each command on an idle SM120 GPU from the repository root. Each run uses fresh temporary winner directories.

```bash
python -m benchmarks.qualify_attention_plans encoder > encoder_plans.json
python -m benchmarks.qualify_attention_plans decoder > decoder_plans.json
python -m benchmarks.qualify_attention_plans encoder --confirm > encoder_confirm.json
python -m benchmarks.confirm_attention_winners uniform mixed bf16 inference > selected.jsonl
python -m benchmarks.confirm_attention_winners --compiled uniform mixed > compiled.jsonl
python -m benchmarks.review_attention_setup --profile uniform > setup_uniform.json
python -m benchmarks.review_attention_setup --profile mixed > setup_mixed.json
```
