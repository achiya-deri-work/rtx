# Training performance and partial adoption on RTX

19 December 2026 · RTX `9ecfce2` · two local RTX 5090s · Torch 2.14.1+cu132

[Reproduction driver](../../benchmarks/review_training_paths.py) · [Timing groups, kernels, memory and numerical checks](training_review.json.gz)

**Update.** The [MLP follow-up](mlp_defaults.md) addresses priorities 1
and 2 below. The [projection-free attention study](mxfp8_flash_attention.md)
addresses priority 3. The [portable plan study](projected_plans.md)
addresses priority 4. The [GQA128 and saved-state study](state_tuning.md)
addresses priority 5. All references to defaults here describe `9ecfce2`. The
driver pins that original configuration in `op-default` and uses the
current schedule in `op-implicit`.

**The largest avoidable cost was in the MLP.** The same six-block Imagenette
training step took 26.421 ms with the constructor defaults and 12.689 ms
with a tuned saved-product plan. Both arms used the same RTX attention.
A second problem affects users who keep their own projections. Passing
row-scaled MXFP8 Q/K to standalone attention lost to BF16 on all three
packed workloads. The integrated square-scaled path won on all three.

## The full update

We restored the FA4 seed 913 [RMSNorm ViT](packed_imagenette_rms.md)
checkpoint and optimizer state before each timing. The mixed batch contains
16 images, 16,384 tokens, 256–2,304 patches per image, width 512, hidden
width 1,024 and eight 64-wide heads. The sequence bound is 4,096. Both
models use the functional MXFP8 attention call with combined QKV.
Timing includes GPU augmentation and staging, forward, loss, backward,
clipping, AdamW and BF16 weight refresh. Disk loading, CPU data preparation,
compile, tuning and restore are outside timing.

| Measurement | Default MXFP8 | Tuned saved MXFP8 |
|---|---:|---:|
| Median update, ms | 26.421 | 12.689 |
| Images/s from median | 606 | 1,261 |
| Gate/up forward across six layers, GPU ms | 5.887 | 0.808 |
| Gate/up derivative with recomputation, GPU ms | 6.998 | 1.029 |
| Attention backward main kernel across six layers, GPU ms | 2.773 | 2.753 |
| Loss | 1.18903 | 1.18903 |
| Global gradient norm | 3.76264 | 3.76253 |

All four timing groups favored the tuned arm. The measured logits were
identical. Both arms had gradient cosine above 0.99998 against their own
eager reference. This tests one update. It does not establish training
equivalence. Kernel durations are diagnostic sums across three additional
replays divided by three. Overlap can make sums exceed elapsed time.

The 2.08× ratio compares two RTX configurations. For the separate
[BF16 MLP control](packed_swiglu.md), the tuned RTX classifier improved
the mixed step by about 5% and the resized step by about 2%.

## Isolating the MLP

The same compiled BF16 SwiGLU reference uses two linears, SiLU and a
multiply. For each comparison the weights, input and upstream gradient
are identical across arms. Times cover the layer and all input and
weight gradients. A ratio above one favors RTX.

| 16,384 × 512 → 1,024 → 512 | BF16 ms | RTX ms | BF16 / RTX |
|---|---:|---:|---:|
| Constructor defaults | 0.813 | 3.141 | 0.259× |
| Explicit prequantization and overlap, recompute | 0.816 | 0.988 | 0.825× |
| Tuned recompute, outer capture | 0.816 | 0.812 | 1.004× |
| First-hit balanced, saved MXFP8 | 0.816 | 0.713 | 1.144× |
| Tuned saved MXFP8, outer capture | 0.820 | 0.675 | 1.215× |

The default on-chip kernels repeat quantization across tiles. With the
selected prequantized recomputation schedule the gate/up forward fell
from 1,064 to 136 µs and the derivative from 1,171 to 164 µs. The tuned
saved path still spent 172 µs recomputing gate/up for the derivative.
What it saves is the **product** for down dW. Its fused derivative also
writes the two packed layouts for dX and dW. The trials changed more
than one schedule choice, so the full margin cannot be attributed to
the storage mode. The largest relative L2 across outputs and gradients
against BF16 was about 6.7% in these synthetic comparisons.

The direct first-hit setup took about 15 seconds and the explicit
saved-product setup about 17 seconds on this system. These include
initialization and warmup work and depend on compiler caches. Keep tuned
policies for recurring shapes. For a manual training graph, start here.

```python
layer = rtx.MXFP8MLP(512, 1024, device="cuda", backward_state="mxfp8")
layer.autotune_(x, measurement_mode="outer_capture",
                tuning_policy=rtx.AutotunePolicy(max_trials=12, allow_bf16_dw=False),
                output_dir="plans/encoder-mlp")
# Compile the surrounding model after warming the actual shapes.
```

For automatic selection, pass `autotune="balanced"` and an
`autotune_cache_dir` at construction. Warm forward and backward outside
capture. The two approaches measure different execution contexts.
Recheck recomputation at other widths. An earlier
[width-512, hidden-768 stack](saved_mlp.md) favored tuned recomputation.

## Which attention boundary to use

| What the model already owns | Current entry point | Practical limit |
|---|---|---|
| Q, K and V after any positional encoding | [`rtx.flash_attention`](../flash_attention.md#keep-your-projections) | BF16 training. Set independent offsets and bounds for packed CA. Native MXFP8 inference is opt-in. |
| Q, K, V and separate RoPE tables | `rtx.qknorm_rope_scale` then `rtx.flash_attention` | Use BF16 outputs as the starting point. The row-scaled MXFP8 backward is slower on the tested packs. |
| Projection weights, including tied weights | `rtx.mxfp8_attention(x, wq, wk, wv, wo, ...)` | Accepts `memory=` for CA. Packed inputs, 8 Q heads, 2 or 8 KV heads, D64/128. Fixed schedule with explicit configuration. |
| Input activations | `rtx.MXFP8Attention` | Owns projections. Pass `memory=` for CA. Supports module calibration, checkpointed norms and prepared inference. |
| Existing PyTorch SDPA calls | [Flash dispatcher](../flash_attention.md#use-pytorch-sdpa-and-varlen_attn) | Check fallback and masking semantics. Rectangular causal SDPA and RTX align different corners. |

The three packs use the same host length vectors throughout. Images use
the mixed 16-image lengths above with a tight 2,304 bound. Cross-attention
uses 16 × 256 queries against the image memory. Text uses eight causal
sequences of 512–4,096 tokens, totaling 16,384, with 8:2 GQA D128.
The other two workloads use bidirectional MHA D64. SA denotes self-attention
and CA denotes cross-attention.

### Start from Q, K and V

Each arm computes only attention and its three gradients, in a CUDA
graph. The control is native Torch Flash forced through SDPA or varlen.
RTX uses `tune_flash_attention` with quick effort. These comparisons
exclude projections and the prologue.

| Workload | Torch Flash ms | RTX BF16 ms | Speedup |
|---|---:|---:|---:|
| Packed images SA | 0.937 | 0.864 | 1.082× |
| Packed image CA | 0.226 | 0.200 | 1.134× |
| Packed causal text SA | 1.928 | 1.936 | 0.995× |
| Dense 16 × 1,024, MHA D64 bidirectional | 0.670 | 0.609 | 1.102× |
| Dense 4 × 2,048, 8:2 GQA D64 causal | 0.445 | 0.328 | 1.352× |

The maximum relative L2 over all five outputs and sets of gradients
was 0.274%. On ragged GQA128 text, the RTX forward kernel saved about
163 µs versus Torch Flash. Its main backward took about 204 µs longer.
The complete training path was within 1% of parity. Investigate backward
on this pack before changing forward scheduling.

### Include projection, Q/K RMSNorm, RoPE, gain and output projection

These fullgraph measurements include all first-order gradients. Both
comparisons use the same BF16 RTX reference with external BF16 projections
and a dense-output RTX prologue. Both standalone variants tune the
attention operation and keep prologue tuning off. The integrated arm
calibrates the entire attention module. The algorithms and tuning
boundaries differ. For each pack the two controls were measured separately.

| Workload | BF16 ms | Row MX Q/K ms | Speedup | BF16 ms | Integrated MX ms | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Images SA | 1.467 | 1.838 | 0.799× | 1.463 | 1.218 | 1.201× |
| Image CA | 0.600 | 0.676 | 0.886× | 0.601 | 0.545 | 1.102× |
| Text SA | 3.298 | 4.204 | 0.785× | 3.285 | 2.538 | 1.293× |

The [standalone Q/K path](../../rtx/_qk_mxfp8_attention.py) selects
its optimized backward for a narrow set of packed causal shapes. All
three cases above use the general backward with separate query and KV
passes. The profiler grouped the kernels named `_backward` at 1,082,
245 and 2,455 µs respectively, including any prologue kernels sharing
that name. The [integrated path](../../rtx/_qk_mxfp8_projected.py)
uses square scales, packs V and projection gradients for attention,
and performs one coordinated backward. Its `packed_backward` took
498, 95 and 925 µs. The largest relative L2 across output and gradients
against BF16 was 9.2% for row MX and 10.9% for integrated MX.
These are local differences on random operands. For optimizer and
convergence evidence see [matched training](unified.md#matched-masked-byte-training).

A separate comparison held the integrated numerical recipe fixed.
The untuned functional call versus the tuned module, both in warmed
eager-captured graphs, took 1.203 → 1.172 ms on images, 0.549 → 0.549 ms
on CA, and 2.611 → 2.475 ms on text. The tuned module combined QKV on
both self-attention packs, saving nine launches, and kept separate
projections on CA. Outputs matched exactly. Peak incremental allocation
increased by about 11 and 36 MiB on images and text respectively.
The small function/module gap cannot explain the row MX slowdown.

## Other shapes and components

| Compiled forward + backward | BF16 ms | RTX ms | Speedup | Output / worst gradient relative L2 |
|---|---:|---:|---:|---:|
| Default SwiGLU, 4,096 × 512 → 1,024 → 512 | 0.224 | 0.891 | 0.252× | 6.61% / 6.66% |
| Tuned saved SwiGLU, same shape | 0.230 | 0.210 | 1.096× | 6.61% / 6.66% |
| Default SwiGLU, 8,192 × 1,024 → 2,048 → 1,024 | 1.516 | 5.664 | 0.268× | 6.61% / 6.70% |
| Tuned saved SwiGLU, same shape | 1.510 | 1.086 | 1.395× | 6.61% / 6.70% |
| MXFP8 linear, 4,096 × 512 → 512 | 0.047 | 0.050 | 0.938× | 3.82% / 3.82% |
| MXFP8 linear, 16,384 × 512 → 512 | 0.130 | 0.129 | 1.019× | 3.82% / 3.82% |
| MXFP8 linear, 16,384 × 512 → 1,536 | 0.368 | 0.305 | 1.213× | 3.82% / 3.82% |
| MXFP8 linear, 16,384 × 1,024 → 3,072 | 1.388 | 0.809 | 1.718× | 3.57% / 3.78% |
| NVFP4 linear, 16,384 × 512 → 1,536 | 0.350 | 0.280 | 1.254× | 13.90% / 3.82% |
| NVFP4 SiTU MLP, 16,384 × 512 → 1,024 → 512 | 0.955 | 0.942 | 1.014× | 23.62% / 19.76% |
| Standalone MXFP8 gate/up with MXFP8 state, 16,384 × 512 → 1,024 | 0.591 | 0.557 | 1.063× | 5.41% / 6.18% |
| BF16 `glu_down`, 16,384 × 2,048 → 512 | 0.373 | 0.372 | 1.003× | 0.36% / 0.43% |

For the small square linear all four groups favored BF16, but the ratios
ranged from 0.74× to 0.95×. Its absolute penalty at the median was about
3 µs. At 16,384 tokens the same square projection was within 2% of parity.
Focus on wide projections before spending more search budget on either
square case. NVFP4 linear and SiTU use MXFP8 gradient products. SiTU
has its own capped BF16 control using FP32 activation math. The large
SiTU differences and small speed margin call for an application-level
quality check before adoption. These rows are synthetic layer errors,
not optimizer-update errors or evidence of convergence.

## BalancedMoE and the tuning decision

The packed image case uses 16 experts, top-4, routed width 128 and a
shared width of 256. The layer includes routing, preparation, shared and
routed experts, aggregation and all first-order gradients. All arms
recompute activations. With explicit tuning off it took 5.430 ms.
Eight trials per component reduced that to 2.760 ms, a 1.966× gain.
The maximum relative L2 was 0.113% across compared tensors. Independent
component calibration took 95 seconds. The shared expert alone still
spent 400 µs in the gate derivative and 375 µs in gate/up forward.

The shared MLP search actually found faster candidates. The on-chip
incumbent measured 1.060 ms in search. Seven prequantized trials took
0.376–0.425 ms. During final confirmation the first challenger sample
failed timing stability. The other five were 0.379–0.384 ms against
1.064–1.066 ms for the incumbent. At the time, the [MLP selection code](../../rtx/autotune/mlp.py)
classified nonstationary timing as a runtime error. The
[qualification rule](../../rtx/autotune/deployment_qualification.py)
required all six samples, so the runtime cached the incumbent.
This is one observed rejection. The logs cannot establish how frequently
it happens in production.

Holding router, routed expert plan, weights, inputs and gradients fixed,
switching only the shared config to prequantized gate, down and
recomputation with overlap reduced the full layer from 2.768 to 1.945 ms
(**1.422×**). The outputs and all gradients matched exactly. Incremental
capture peak stayed at 412.9 MiB per arm. This control changed several
fields of the shared schedule together.

Finally we loaded the **exact rejected configuration** from the timing
journal. Keeping routing and routed expert configs identical, the full
layer went from 2.733 to 1.807 ms (**1.509×**). All four groups favored
the challenger by 1.496–1.518×. The forward matched exactly and the
largest gradient difference was 0.0116% relative L2. Peak incremental
allocation was 412.9 versus 412.7 MiB. This diagnostic does not override
the cached decision. The [archive](training_review.json.gz) includes the
eight search trials, original qualification and both replay configurations.

## Other API and training risks

* **Policy introspection.** On a fresh cache-only launch after training
  warmup, the saved MLP used prequantized gate, down and recomputation
  with fused gradient packing and reblocking. `policy_for(x)` reported
  three on-chip stages with both features off. The
  [method](../../rtx/mlp.py) previously handled only bound plans and
  explicitly installed shape entries. It now reads the [first-hit cache](../../rtx/_mlp_autotune.py)
  too. See [export and inspection](../mxfp8_mlp.md#checkpoints-and-tuning-policies).
* **Saved-state search coverage.** [NVFP4 MLP selection](../../rtx/_nvfp4_mlp_autotune.py)
  keys and measures recomputation even for saved SiTU, as seen in the
  [saved dispatch](../../rtx/_saved_mlp.py). The
  [standalone GLU tuner](../../rtx/autotune/glu.py) measures forward,
  while training uses a shape-derived [backward config](../../rtx/_glu_saved.py).
  These are coverage gaps. The timings above do not measure the possible
  gain from a state-specific search.
* **Graph pools and padding.** In the earlier [graph study](attention_scratch.md),
  one fixed offset buffer saved 1,612 MiB across 12 attention layers
  for less than 1% replay cost. The same choice can increase routing
  capacity. With E36 top-6, 16 → 64 slots increased the
  [MoE layer](saved_moe.md#routing-and-empty-sequence-slots) from
  3.080 to 3.950 ms and peak from 552.5 to 735.2 MiB. Calibrate slot
  counts on the actual stack.
* **Inference.** Reuse the [frozen-model measurements](../attention_inference/README.md)
  and [prepared attention profiles](unified.md#frozen-inference) separately
  from the training results above. DINOv3 at 224² and TinyLlama at
  512 tokens were near parity with FA4. DINOv3 at 1,024² reached 1.162×
  and Ettin at 4K reached 1.109×. For fixed encoder memory the prepared
  CA layer gained 3.26× against the unprepared module. Those studies used
  different workloads and were not rerun here.
* **Precision.** Keep BF16 projection gradients as the default.
  [The existing matched projection study](unified.md#projection-gradients)
  found only 1.002–1.005× on the block with 11.54–12.45% gradient
  differences. The [MoE card swap](saved_moe.md#packed-byte-training-with-36-experts)
  found only 0.56% same-card throughput improvement from saved gate/up.
  Do not generalize the SwiGLU product results to all saved activations.

## Recommended engineering order

1. **Retry noisy finalist measurements.** Retry complete pairs with
   longer samples under a bounded budget. Keep the existing quality,
   stability, margin and minimum-round gates. Make inconclusive timings
   visible and eligible for later qualification. Distinguish timing noise
   from numerical or kernel failure. Test the recorded failed round,
   persistent noise and genuine validation failures independently.
2. **Improve the untuned MLP and make selected policies inspectable.**
   Compare shape-specific prequantized seeds against the default before
   changing dispatch. Keep saved-state precision explicit. Expose the
   actual cached configuration and selection source for the requested
   phase and graph mode. Verify it survives serialization and replay.
3. **Expose the fast attention arithmetic below the layer.** Start with
   an opt-in packed BF16 Q/K/V → BF16 O training function for callers
   who own all projections. A single signature with separate Q and KV
   offsets covers SA and CA. Accept post-RoPE inputs and return per-head
   O. Let the caller supply dO in backward, with no identity projection.
   Keep the fused output projection path available. Reuse the panel
   kernels with a dedicated dO packing path and preserve FP32 dQ.
   Measure packing, output conversion and all three gradients against
   the full BF16 composition before recommending it. The integrated
   timings are an opportunity estimate, not a prediction for this API.
4. **Make tuning portable between functions and modules.** Use the
   existing `tune_flash_attention` → `plan=` pattern for projected
   attention with explicit weights. Include independent length samples,
   gradient mask, projection and scratch policy in compatibility checks.
   Keep the existing function names for compatibility. Test unequal
   CA, empty slots, changing offsets and fullgraph backward.
5. **Prioritize ragged GQA128 backward and state-specific tuning.**
   Profile the two gradient passes and V/dO preparation before adding
   schedules. Keep the small square linear case as a regression check.
   Qualify saved SiTU and standalone gate training against their own
   full backward workloads.

## Measurement and reproduction

There are 35 paired comparisons. Each uses five warmups per arm and
16 CUDA-event observations per arm in `ABBABAAB`, `BAABABBA`,
`BAABABBA`, `ABBABAAB` order with four-second gaps. Reported times
are pooled medians. Speedup is the reciprocal of the median of four
within-group candidate/control latency ratios. The archive stores
P50/P95/P99 in milliseconds using inclusive interpolation. With just
16 samples per arm the tails are descriptive. For the classifier the
P95/P99 fell from 26.61/26.66 to 12.99/12.99 ms. Treat changes below
2% as parity. Clocks were unmanaged. Both cards were idle at preflight.
The archive records before/after device readings per pair. No comparison
uses different GPUs for the two arms.

The reference for each projection, MLP and GLU is a fullgraph Inductor
BF16 implementation with max autotuning and the same BF16 inputs,
weights and upstream gradients. The full compositions use those same
[compiler options](../../benchmarks/compiled_packed_imagenette.py).
Raw attention and the function-versus-module pairs use direct CUDA
graph capture. MoE uses fullgraph Inductor without internal CUDA graphs.
Timing excludes cold search. The profiler runs after timing. Per-kernel
durations may overlap, and allocator peaks above a warmed baseline
exclude retained caches. One shape and seed per row do not characterize
all data distributions. No fresh upstream FA4, laptop or convergence
run was part of this review.

Use the [supported stack](../installation.md), CUDA profiling support
and one visible GPU. Start each suite in a fresh output directory to
measure cold selection. The optional external paired timer has an
in-repository fallback using the same orders and estimator.

```bash
python -m benchmarks.review_training_paths --output runs/raw \
  raw-images raw-cross raw-text raw-dense raw-causal64
python -m benchmarks.review_training_paths --output runs/projected \
  projected-images projected-cross projected-text
python -m benchmarks.review_training_paths --output runs/compose \
  mxfp8-images integrated-images mxfp8-cross integrated-cross mxfp8-text integrated-text
python -m benchmarks.review_training_paths --output runs/gates \
  op-default_16384_512_1024 op-recompute_16384_512_1024 op-saved_16384_512_1024 op-glu_16384_2048_512
python -m benchmarks.review_training_paths --output runs/options \
  op-prequant_16384_512_1024 op-auto_16384_512_1024 op-gate_16384_512_1024
python -m benchmarks.review_training_paths --output runs/transfer \
  op-default_4096_512_1024 op-saved_4096_512_1024 op-default_8192_1024_2048 op-saved_8192_1024_2048
python -m benchmarks.review_training_paths --output runs/linear \
  op-linear_16384_512_512 op-linear_16384_512_1536 op-linear_4096_512_512 op-linear_16384_1024_3072
python -m benchmarks.review_training_paths --output runs/nv \
  op-fp4linear_16384_512_1536 op-situ_16384_512_1024
python -m benchmarks.review_training_paths --output runs/moe moe-images shared-images
```

For the exact challenger comparison, use the shared MLP qualification
matching the selected incumbent. A fresh run may select a different winner.
For the classifier, supply the image cache, trained checkpoint and
16,384-token plan from the [packed SwiGLU study](packed_swiglu.md).

```bash
python -m benchmarks.review_training_paths --output runs/moe \
  --qualification "$QUALIFICATION" challenger-images
python -m benchmarks.review_training_paths --output runs/vit \
  --data "$IMAGES" --checkpoint "$CHECKPOINT" --plan "$PLAN" vit-mixed
```
