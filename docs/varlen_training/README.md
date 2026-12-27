# Variable-length training review

[Matched 1B TinyStories runs](text/README.md) compare fixed windows and real document boundaries through 127.95M tokens per arm. The [wide-pack qualification](wide/README.md) covers 65–256 slots and distribution-aware tuning.

**Update for P0–P2.** [Segmented Sinkhorn with pooled assignment](pooled/README.md) is now available in BalancedRouter and BalancedMoE. The review below records the earlier baseline and the original implementation plan. Its independent routing measurements remain useful when samples must be isolated.

This review covers bidirectional training on two RTX 5090s with Torch 2.15.0+cu132 and CuTe DSL 4.9.0, from a working tree based on `9b2f4c4` including compact fixed-length Sinkhorn. [Measurements](measurements.json) and [probe sources with kernel hashes](probes.tar.gz) accompany the review. The proposals below have no effect on runtime defaults.

## The contract to preserve

Use contiguous BF16 `x[T,D]`, where **T is the sum of the real sequence lengths**, and contiguous device int32 `cu_seqlens[B+1]`. The offsets begin at zero, end at T and never decrease. Repeated offsets represent empty samples. T must be positive. A host integer `max_seqlen` bounds every sequence on every replay. Individual lengths can be odd and need no tile alignment. An output or residual occupies exactly T rows. Padding that a kernel needs stays internal.

This example uses today's independent routing. The caller builds positions when packing, outside the captured step.

```python
import torch
import rtx

lengths = [513, 0, 31, 512, 993]
cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
pos = torch.cat([torch.arange(n) for n in lengths]).to("cuda")
freq = 10000.0 ** (-torch.arange(32, device="cuda").float() / 32)
angle = pos.float()[:, None] * freq
x = torch.randn(sum(lengths), 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
attn = rtx.MXFP8Attention(512, num_heads=8, device="cuda")
moe = rtx.BalancedMoE(512, 32, 128, top_k=4, shared_hidden_features=256,
                      backend="mxfp8", autotune="off", device="cuda")
y = x + attn(x, cu_seqlens=cu, max_seqlen=1024, sin=angle.sin(), cos=angle.cos())
z = y + moe(y, cu_seqlens=cu)
z.float().square().mean().backward()
```

This is a wiring example. Add the model's prenorms, loss and optimizer separately. For images the packer can supply spatial positions. For text, reset RoPE at the actual sequence starts. If the offsets change, update positions, supervision indices and labels together. A flat `arange(T) % 512` works only for a fixed 512 layout. Derive metadata from host lengths during collation or generate it once on device. Avoid a per-layer GPU-to-host read.

## What currently works

| Path | Actual behavior | Limitation |
|---|---|---|
| [BalancedRouter](../../rtx/routing.py) and [BalancedMoE](../../rtx/moe.py) | `[T,D]` plus offsets runs independent Sinkhorn, QB, repair and per-sequence aligned expert slots. `[B,L,D]` generates regular offsets. | Omitting offsets on flat input gives one global soft and hard pool. Neither public mode gives the 1B rule. |
| [Segmented CUDA router](../../rtx/_routing_varlen.py) | GPU validation, segmented reductions, one conditional repair loop, stable real-token inverse map, E ≤ 128 and K ≤ min(E,32). | Logical dummies enter the solver. Strict padding checks divisibility per sample. The backward saves full FP32 history. |
| [Fixed sequence transport](../../rtx/_routing_sequence.py) | Real-only per-sample Sinkhorn with fractional soft targets and pooled hard quotas. Compact factors are available for eligible schedules. | One common length, integral aggregate quota and explicit schedule required. |
| [SiTU experts](../../rtx/experimental_situ_moe.py) and [optimizer-owned experts](../../rtx/optim/_experts.py) | Single expert bank over all sequences. Handles padding through the gather path. Shared expert sees real tokens once. | Token-order saves depend on the full scatter. Holes, unaligned totals or capacities disable it on the optimizer path. |
| [ConstrainedMoE](../../rtx/constrained.py) and [E128Router](../../rtx/experimental_e128.py) | Constrained routing has variable fanout in one pool. E128 uses a specialized fixed layout. | Neither provides arbitrary per-sample boundaries. |
| [MXFP8Attention](../../rtx/self_attention.py) | Packed self and cross attention with separate Q/KV offsets, head dimensions 64/128, grouped heads, optional FP32 compact RoPE and Q/K norm. | 1–64 slots, positive totals and bounds up to 8,192 on each side. Extended head geometries require Q/K norm, fixed tables and compatible saved state. |
| [MXFP8 core](../../rtx/_mxfp8_flash_attention.py) | Post-RoPE BF16 Q/K/V shaped `[T,H,d]`, sequence-local 32×32 squares and first-order training gradients. | Metadata values and upper bounds are caller obligations. The Torch MXFP8 provider is for inference. Use RTX's training API here. |
| [1B block](../../benchmarks/packed_training_models.py) and [large batch adapter](../../benchmarks/train_packed_batch.py) | Fixed 512, shared positional tables and grouped attention for wide batches. | The FFN gets no offsets. SequenceRouter accepts and ignores offsets. The grouped attention shortcut reuses offsets and tables across equal groups. |

The public router returns global real-token IDs, weights and an inverse map. Validate real routes through the inverse, since dummy slots can carry safe IDs. A nonzero-weight test can lose underflowed real routes. The [checkpoint policy](../../rtx/moe.py) preserves hard decisions separately from expert activation saves.

## What was measured

### Integrated training

The [stack probe](probes.tar.gz) exercised D512, eight D64 heads, E32, top-4, H128 and a 256-wide shared expert. The 2,049-token case switched from `[513,0,31,512,993]` to `[127,386,512,1024,0]` on the same captured buffers. A loss gradient supported on the first 513 rows covered one sample before the switch and two afterwards.

| Backend | Optimizer ownership | Tested execution | Outcome |
|---|---|---|---|
| MXFP8 | Unbound | 2,049, fullgraph + CUDA replay | Finite forward, dX and 109 parameter gradients. Matched fresh execution in this probe. |
| MXFP8 | AdamW | 2,048 and 2,049, fullgraph + CUDA replay | Finite. Max per-tensor relative L2 replay difference 0.000072. |
| NVFP4 forward, MXFP8 backward | Unbound | 2,049, eager | Finite forward and gradients. |
| NVFP4 SiTU | Unbound and AdamW | Eager, plus AdamW fullgraph + CUDA replay at 2,049 | Finite. Matched fresh execution exactly when stochastic rounding used the same CUDA generator state. |

All cases produced zero dX outside the supervised sequences, changed the attention output when boundaries moved and stayed finite after one optimizer update. The update ran outside the captured graph. AdamW here used its default MXFP8 attention projections. The initially unmatched SiTU RNG comparison reached 0.755 relative error on one gradient. Resetting the generator before comparison eliminated that difference. These probes check integration, not convergence. Another 13 routing and 16 attention tests passed, including independent reference, replay and training cases.

### Routing cost and storage

Measured one router including affinity, assignment, metadata and backward. Each median uses 24 CUDA-event blocks of five graph replays per path, interleaved, with one seeded score fixture. The fixed reference always sees length 512. The uneven case repeats `[0,63,704,1281]`. These timings compare current implementations with different semantics. They cannot predict the exact speed of a future ragged pooled implementation.

| T, B, E, D | Fixed sample Sinkhorn + pooled assignment, factors | Independent, all 512 | Independent, uneven | Slots per expert, pooled → independent bound |
|---|---:|---:|---:|---:|
| 51,200, 100, 100, 1,024 | 2.038 ms | 8.004 ms | 9.519 ms | 2,048 → 5,216 |
| 8,192, 16, 32, 512 | 0.431 ms | 0.710 ms | 0.827 ms | 1,024 → 1,504 |

Both paths used explicit schedules with streaming quota selection. The E100 packed path rejected the fixed recipe's cached quotas, even with cache items zero while early exit remained enabled. For this geometry B×E is 10,000. The current generic limit for either option is 1,024. The [tuner](../../rtx/autotune/varlen_routing.py) filters these options. The numbers are diagnostic medians with tuning off. They do not isolate the cost of any single kernel.

At E100, K4, independent balancing needs a multiple of 25 logical rows per sample. A 512-token sample therefore schedules 525, giving 21 slots per expert, rounded to 32. For exactly 100 such samples that is 3,200 slots. The graph reserves **5,216** to support changing boundaries at fixed T and B. SiTU rounds the bank stride to **5,248**, or **2.5625×** the useful 2,048. Even empty slots expand the bound.

Across 12 layers, the generic transport allocates 53,600 scheduled rows and saves **2.396 GiB** of iteration history versus **0.256 GiB** for the [fixed factors and scores](../packed_1b_results/vram/sinkhorn/README.md). If all padded H256 gate/up BF16 tensors survive to backward, they alone occupy 6.006 GiB versus 2.344 GiB. These are shape calculations. No complete ragged 1B VRAM peak was measured. The [serial workspace](../../rtx/routing_workspace.py) currently shares fixed hard-routing arenas only. Independent mode would also lose that saving. Do not sum these estimates into a measured device peak.

### Attention bounds and projections

On the second 5090, the public bidirectional MHA64 core ran 8,192 tokens, 16 slots and eight heads. Each measurement includes forward, packing and dQ/dK/dV, with 24 interleaved timed groups of ten replays. QKV and output projections are excluded.

| Repeated lengths | Tight bound | Tight F+B | Bound 4,096 | Added time |
|---|---:|---:|---:|---:|
| 512 | 512 | 132.4 µs | 145.5 µs | 9.9% |
| 127, 385, 656, 880 | 880 | 172.6 µs | 188.6 µs | 9.3% |
| 0, 0, 31, 69, 512, 512, 1024, 1948 | 1,948 | 283.0 µs | 294.2 µs | 4.0% |

Compare within rows. Attention work changes with the sum of squared lengths. Across bounds the outputs matched exactly and gradient relative L2 differences were at most 0.000012. The [CuTe launch](../../rtx/kernels/mx_attention_cute.py) uses the host bound for grid size and current device offsets for valid tiles. Tight uniform geometry also enables full-tile specialization. Length skew alone does not justify a new scheduler yet.

The D1024, 16-head Muon probe with direct NVFP4 projections passed forward and dX at 12,800 tokens with 25 unequal slots and 8,192 with 64. At 12,799 tokens both the direct projection and the [fused RMSNorm producer](../../rtx/optim/_prenorm.py) rejected the tail. At 65 and 100 slots the producer passed and attention failed validation. The [64-slot limit](../../rtx/_qk_mxfp8_schedule.py) is a software eligibility limit. A larger range needs qualification of each packer, launch, scratch formula and tuner. The fixed trainer's two groups of 50 do not solve the general case.

### Isolation extends beyond the router

A separate E100 probe used D1024, H256, top-4, a 256-wide shared expert, RMSNorm, Muon, delayed NVFP4 expert weight publication and the token-save request. It ran one layer on 12,800 tokens with lengths `[513,0,31,512,1504]` followed by twenty 512s. The first sample was held fixed. The output differences below are relative L2 against that sample's original **branch** output before residual addition.

| Change to other normalized samples | Global absolute peak | Routed change | Shared change |
|---|---:|---:|---:|
| Repeat original | 5.5000 | 0 | 0 |
| Redraw companions | 5.3750 | 14.62% | 14.57% |
| Same redraw, restore peak with one value | 5.5000 | 0 | 0 |
| Original companions, change one value | 5.5625 | 12.66% | 12.60% |

The first sample's inverse indices and selected mixture weights were identical throughout. dX outside the supervised sample was zero. One optimizer update remained finite. The [activation factor](../../rtx/_frozen_situ.py) still depends on a [global input peak](../../rtx/kernels/situ_eden_peaks.py), even with delayed **weight** publication. Changing this peak moves NVFP4 quantization thresholds. A detached scale can affect forward while contributing no cross-sample autograd derivative. This is a packing sensitivity at random initialization. It says nothing quantitative about validation loss or trained residual error.

For independent semantics, test a fixed calibrated outer factor and a per-sample outer factor, with per-token factors as an accuracy control. Inspect clipping, error relative to a BF16 reference and extra traffic. For pooled training, cross-sample competition is intentional. Keep the current scaling policy as the control until a matched comparison warrants changing it. Include projection scales in a whole-block isolation test too.

## Recommended implementation order

1. **Give the trainer one source of boundaries.** Keep the existing tensor API. Pass the same offsets to attention and FFN and supply the true bound and positions. Have fixed-only adapters reject incompatible metadata. Preserve independent behavior by default. Add an explicit pooled assignment option to BalancedRouter and BalancedMoE. Example spelling under consideration is `routing_scope="sequence_sinkhorn_pooled"`. Treat it as a distinct model policy in checkpoints and tuning. It is bidirectional and allows other samples to affect hard choices. Do not use it for causal decoding.
2. **Implement real-token segmented Sinkhorn with pooled QB and repair.** For sequence length L, row target K and column target LK/E, use fractional soft mass. Skip empty segments before taking logs. Keep original token order. Save FP32 scores and per-iteration row and column norms and shifts. Reuse the existing flat assigner and serial routing scratch. Start with a staged CuTe reduction and a device-side boundary map shared across layers. Validate against FP64 per-sequence transport followed by a single hard pool. Equal 512-length batches must recover the existing recipe with matched rounding and tie order.
3. **Keep expert GEMMs dense in the pooled case.** For integral TK/E and a full aligned bank, retain the current scatter, token saves and prepacked updates. For a nonintegral total, first support one minimal pool tail with zero mixture weight and no loss rows. Define the dummy assignment policy explicitly. An alternative is a deterministic floor/ceil split of total slots across experts with rotating remainder. Measure the change in expert selection before adopting it. Never add synthetic tokens to soft normalization or attention. Add a masked scatter for partially occupied tiles only after profiling the fallback.
4. **Remove the training shape cliffs.** Qualify 65, 100, 128 and 256 sequence slots in the CuTe attention path, including empty and highly skewed packs. Prefer a single device-offset launch. Check all signed indexing, tile and scratch limits before widening eligibility. Provide internal masked tails for direct NVFP4 joint QKV, O and the RMSNorm producer. A first implementation can zero-pad only the GEMM operand, trim before attention and mask the dW tail. Keep the existing aligned kernels for full tiles.
5. **Tune for distributions and verify whole updates.** Keep an explicit fast path for token-budget batches. For E100, K4 and a 128-row expert panel, T divisible by 3,200 gives full panels. For E32 it is 1,024 and for E128 it is 4,096. This is a packing preference, never an input validity constraint. Use a small set of T, slot-count and length-bound buckets. Warm each compiled graph before capture and change values in place. Changing T or the slot count changes storage and may require a new specialization. Do not count padding as trained tokens.

### Autotuning and release checks

The [packed router tuner](../../rtx/autotune/varlen_routing.py) reads the full length vector on cold selection and keys persistent winners on it. The [hot binding](../../rtx/_routing_varlen_autotune.py) reuses an exact T/B geometry across different boundaries. A new process can miss a winner for a permutation of the same lengths. The [attention tuner](../../rtx/autotune/self_attention.py) accepts multiple host length profiles per compatible bucket. The [optimizer-owned path](../../rtx/optim/_layers.py) selects a native attention plan separately from [projection tuning](../../rtx/optim/_tuning.py). Reusing the public module's tuned attention plan is not automatic.

Start with explicit schedules and a few representative packs. Evaluate balanced, long-tail, empty-heavy and image-like distributions with the same token budget. Track active slots, max length, sums of squared lengths and rounded tile counts. Compare an order-independent length histogram key with exact-profile reuse, keeping a separate ordering stress test. Require measured gains before adding persistent schedulers or a larger search. Include cold compile time, cache misses, graph count, actual slot fill, high-water VRAM and steady tokens/s.

**Before declaring full support**, require these checks on both training recipes.

- Exercise 1, 16, 64, 65, 100 and 128 slots with leading, interior and trailing empties. Test singletons, 31/32/33, 127/128/129, 511/512/513, 2K, 4K and 8K. Include unaligned totals, E32/E100/E128, H128/H256, D64/D128 attention, MHA/GQA, and unequal Q/KV packs.
- Check the packer for invalid endpoints, decreasing offsets and understated bounds. Reject all-empty batches before execution. Verify isolation by changing one companion, then by moving the same sequence to a different physical offset. Control RNG and distinguish route changes, quantization drift and true off-sequence gradient leakage.
- Check every dX, router gradient, expert and shared dW, Q/K/V/O gradient, norm and scale gradient. Compare deterministic forward on matched routes and sampled gradients with matched random draws. Verify fresh execution, compiled replay, two outstanding forwards, checkpoint restore and both AdamW and Muon updates.
- Run a matched 12-layer E100 test with the exact 51,200-token data budget, alternating pack histograms on the same capture. Compare full-step time, saved activation bytes, throughput and validation at matched data. The present study does not qualify that run.

## Reproduction

Extract [the probes](probes.tar.gz) into a temporary directory and set `P` to it. Run from the RTX tree in the supported environment. The sources represent the measured probes, including the reference with independent stochastic draws. Each script runs in a fresh process. The two arrays of times in each routing record are ordered fixed then independent. The fixed measurement ignores the uneven offsets by construction. The two attention arrays are tight then loose. All times are in ms. The measurement file contains p95 and p99 per group, with p99 the largest of 24 samples.

```bash
export PYTHONPATH="$PWD" RTX_ROUTING_HARD_CACHE_ENTRIES=32
export PYTORCH_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum -c "$P/source.sha256"
CUDA_VISIBLE_DEVICES=0 python "$P/routevar.py"
CUDA_VISIBLE_DEVICES=1 python "$P/attbound.py"
CUDA_VISIBLE_DEVICES=0 python "$P/testvar.py" mxfp8:0:2049:1 mxfp8:1:2049:1 mxfp8:1:2048:1
CUDA_VISIBLE_DEVICES=1 python "$P/testvar.py" nvfp4_situ_eden:1:2049:0 nvfp4_situ_eden:1:2048:0 nvfp4_situ_eden:0:2049:0 nvfp4:0:2049:0
CUDA_VISIBLE_DEVICES=1 python "$P/isovar.py"
CUDA_VISIBLE_DEVICES=1 python "$P/testvar.py" nvfp4_situ_eden:1:2049:1
CUDA_VISIBLE_DEVICES=1 python "$P/testvar_rng.py" nvfp4_situ_eden:1:2049:1
CUDA_VISIBLE_DEVICES=0 python "$P/mix1b.py"
CUDA_VISIBLE_DEVICES=0 python "$P/peakvar.py"
CUDA_VISIBLE_DEVICES=0 python "$P/projections.py"
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_routing_varlen.py -k 'cuda_native_pools or cuda_compiled_graph or cuda_compiled_packed_optimizer_steps or cuda_realistic or cuda_tiny or cuda_packed_first_hit or cpu_full_moe or varlen_workspace'
CUDA_VISIBLE_DEVICES=1 python -m pytest -q tests/test_mxfp8_self_attention.py tests/test_qk_mxfp8_attention.py -k 'capture or packed or empty or mxfp8_projection_training or mxfp8_cross_projection_gradients'
```
