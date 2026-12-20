# Where packed transformer training spends time and memory

19 December 2026 · two local RTX 5090s · Torch 2.14.1+cu132 · SM120

The [training memory study](training_memory.md) covers selective checkpointing,
row-scaled CuTe attention output, shared backward buffers and device budgets
for a 307M packed encoder and a 321M causal byte decoder.
The [RMSNorm and SwiGLU study](rms_mlp.md) compares BF16, dual and
checkpointed RMSNorm outputs feeding the MXFP8 gate/up projection.
The [square scaling study](square_mlp.md) checks sharing a 32×32 MXFP8
RMSNorm output between gate/up forward, recomputation and dW.

The [wider-head qualification](qualification.md) covers FA2 and FA4,
matched encoder and decoder training, and graph memory during tuning.
The [packed CuTe follow-up](cute_packed.md) covers setup costs, asymmetric
cross-attention and head layouts from 4 to 32 query heads.
The [projected CuTe and saved SwiGLU study](projected_cute.md) measures
compiled packed training blocks at widths 512, 1024 and 2048.
The [training review](training_review.md) compares constructor defaults,
tuned layers, functional attention and full Imagenette updates.
The [bidirectional precision study](bidi_numerics.md) isolates K rounding
and tests BF16 attention in the final three layers of packed encoders.
The [K-centering study](bidi_center.md) measures how much of that error
can be removed before quantizing the post-RoPE keys.
The [gain correction study](bidi_gain.md) tests per-token K and QK
corrections in packed training and the fused RMSNorm–RoPE prologue.
The [CuTe training study](cute_panels.md) compares native and mixed
backends and reports the longer two-seed K-fit results.
The [CuTe tuning follow-up](cute_tuning.md) measures 20 matched training
pairs and documents the SM120 compiler and scheduling choices.
The [K correction and CuTe saved-state study](cute_gain_cost.md) measures
the incremental cost of K fitting and checks the GLU, MLP and expert ports.
The [packed attention and saved activation follow-up](cute_scale_groups.md)
checks backward prefetch and grouped scale stores against those controls.
The [batch-size replay](bidi_batch.md) measures gradient and AdamW errors
from 16,384 to 524,288 tokens per update.
The [GQA128 and saved-state study](state_tuning.md) profiles packed causal
attention and tests full training schedules for saved SiTU and standalone gates.
The [SwiGLU follow-up](mlp_defaults.md) measures the improved untuned
training schedule and recovery of a previously rejected shared-expert plan.

[MXFP8 attention with caller-owned projections](mxfp8_flash_attention.md)
measures packed Q/K/V training alone and inside a compiled attention sublayer.

The [portable plan study](projected_plans.md) compares eager and compiled
calibration on held-out packs with caller-owned weights.

[The unified attention study](unified.md) covers full-block profiling, projection gradients,
matched BF16 and MXFP8 training, and cached inference.

[Projected cross-attention](cross_attention.md) compares self-attention and
cross-attention with matched tuning and tests unequal encoder and decoder lengths.

[BalancedMoE activation storage](saved_moe.md#gate-and-up-storage) compares saved products, gate/up precision, expert outputs and packed router repair.

[Packed ViT SwiGLU](packed_swiglu.md) compares compiled MXFP8 and BF16
training with the same weights, including full classifier updates.

**Follow-up** · [MLP tuning and saved-product fusion](saved_mlp.md)
compares independently tuned schedules and reports when separate decode wins.
The [attention and QKV study](attention.md) measures long backward scheduling,
shared projection gradients and checkpointing the input norm.
The [direct dV follow-up](direct_qkv.md) tests the supported checkpoint
option and removes the separate dV copy.
The [native output study](native_output.md) tests direct MXFP8 projection
and saved O on a 151M encoder.
The [MXFP8 projection backward study](output_backward.md) compares token-axis
rescaling and square scaling with matched tuning budgets.
The [fused backward follow-up](fused_output_backward.md) reuses dY and O
and measures the benefit of eliminating the BF16 dO temporary.
The [corrected O study](output.md) measures direct packed stores, projection
and backward with a four-bit correction.
The [151M encoder study](convergence.md) compares training trajectories
for the original and combined projections before the direct dV change.

**Start with operand reuse.** On a mixed 16-image encoder, changing the MLP
schedule alone made the four-layer forward and backward **1.66× and 1.67×**
faster in separate paired runs. The existing prequantized kernels prepare
operands once per projection and share them across thread blocks. The default
on-chip schedule repeats that work. Both runs used saved MXFP8 products,
overlapping backward, identical BF16 weights, the same attention and the
same input and upstream gradient. These are explicit schedules with tuning
off. This comparison says nothing about the margin over an autotuned winner.

```python
cfg = rtx.MXFP8MLPConfig(
    gate_backend="prequant", down_backend="prequant",
    recompute_backend="prequant", backward_overlap=True,
)
mlp = rtx.MXFP8MLP(512, 768, config=cfg, device="cuda",
                   backward_state="recompute")
```

Use this as a candidate. Saving the product in MXFP8 is optional. In the
faster schedule it bought only about 2% over recomputation on this stack
and increased peak allocation. The [earlier 8K study](../saved_glu/README.md)
used different schedules and a different memory boundary.

## Scope and timings

Four pre-LayerNorm blocks, two residual adds per block, eight query heads,
compact RoPE tables, Q/K RMSNorm and learned gain, square MXFP8 attention,
BF16 Q/K/V and output projections, native MXFP8 SiLU MLP with hidden width
1.5× model width. D64 uses width 512 and D128 uses 1024. The supplied
upstream gradient requests input and all parameter gradients. Model weights,
inputs and upstream gradients are synthetic. Image-like token counts test
packing, with no actual image loader or image checkpoint.

Fullgraph Inductor, static shapes. Each row uses **prequant and saved MXFP8**.
Times in ms are medians of 24 warmed CUDA-event samples. Forward and backward
were timed separately at the autograd boundary. Compiled and graph are
independent joint timings for ordinary compiled execution and explicit
CUDA graph replay. No optimizer, data movement into the model, compilation,
calibration, profiling, or capture setup is timed. Peak is incremental
allocated MiB above the warm compiled starting point, excluding graph pools.
P95 and P99 use nearest rank. At 24 samples P99 is the maximum.

| Pack | Attention | Fwd | Bwd | Compiled | Graph | Graph P95 / P99 | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 × 256 | Bidi MHA64 | 1.582 | 3.394 | 4.952 | 1.912 | 1.919 / 1.919 | 146.1 |
| 16 × 1024 | Bidi MHA64 | 2.210 | 5.380 | 7.481 | 7.481 | 7.536 / 7.544 | 570.1 |
| 16 mixed images | Bidi MHA64 | 2.487 | 6.327 | 8.735 | 8.743 | 8.759 / 8.761 | 570.1 |
| 4 × 4096 | Bidi MHA64 | 3.481 | 9.981 | 13.358 | 13.367 | 13.443 / 13.641 | 570.1 |
| 2 × 8192 | Bidi MHA64 | 4.815 | 14.824 | 19.569 | 19.489 | 19.558 / 19.576 | 570.1 |
| 16 mixed images | Bidi MHA128 | 6.380 | 16.253 | 22.502 | 22.477 | 22.505 / 22.506 | 1133.8 |
| 8 mixed text | Causal GQA64 | 2.072 | 5.542 | 7.535 | 7.465 | 7.497 / 7.519 | 519.1 |
| 8 mixed text | Causal GQA128 | 5.120 | 14.327 | 19.539 | 19.376 | 19.406 / 19.507 | 1032.3 |

All but the first use 16,384 tokens. Images use two repetitions of
[256, 576, 1024, 1600, 2304, 400, 784, 1248]. Text uses
[512, 1024, 1536, 2048, 3072, 4096, 2816, 1280] and two KV heads.
The bound is the largest length. Holding token count fixed still changes
the sum of squared lengths. The shorter uniform run cannot isolate a packing
penalty. D128 also changes model width and MLP work.

### Controlled comparisons

A and B alternate in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with
four-second gaps. Each arm has 16 samples, one step per sample. The ratio
is the reciprocal of the median of the four within-group B/A latency ratios.
Raw medians pooled across groups can give a slightly different ratio.

| A → B, mixed images unless specified | Median A → B ms | Speedup | Group B/A range |
|---|---:|---:|---:|
| On-chip → prequant, GPU 0 | 13.980 → 8.408 | 1.663× | 0.601–0.604 |
| On-chip → prequant, GPU 1 | 13.416 → 8.030 | 1.672× | 0.597–0.600 |
| Saved product → recompute, prequant GPU 0 | 8.435 → 8.608 | 0.981× | 1.017–1.022 |
| Saved product → recompute, prequant GPU 1 | 8.070 → 8.232 | 0.979× | 1.018–1.022 |
| Compiled → graph, prequant, 16 × 256 | 5.000 → 1.922 | 2.637× | 0.377–0.391 |
| Compiled → graph, prequant, mixed | 8.743 → 8.446 | 1.030× | 0.909–0.988 |

The first four rows compare two captured graphs. The last two include
host submission delays visible to the GPU in A. The mixed graph benefit
varied across blocks and was negligible in the unpaired sweep. Keep manual
capture optional. Timings come from the same GPU within each pair.

## What is exposed after prequantization?

These percentages use **summed GPU kernel duration** from one Nsight Systems
graph replay each. Simultaneous kernels count separately. They are a way to
rank work, not additive wall-clock savings. Projection includes the custom
output dgrad, which also packs dO, reduces delta and initializes dQ. QKV
format includes Q/K forward and backward and V packing. The final column
includes residuals, normalization, reductions and small fills.

| Pack | MLP | Projections | FA fwd | FA bwd incl. KV reduction | QKV format | Other |
|---|---:|---:|---:|---:|---:|---:|
| MHA64 16 × 256 | 45.2% | 36.8% | 1.8% | 5.9% | 4.6% | 5.8% |
| MHA64 mixed images | 38.7% | 25.2% | 5.6% | 22.1% | 3.2% | 5.2% |
| MHA64 4 × 4096 | 26.1% | 16.8% | 10.9% | 40.5% | 2.2% | 3.5% |
| MHA64 2 × 8192 | 17.2% | 11.1% | 14.4% | 53.4% | 1.5% | 2.3% |
| MHA128 mixed images | 37.4% | 35.3% | 3.8% | 15.4% | 3.9% | 4.2% |
| GQA64 mixed text | 42.4% | 18.8% | 6.2% | 24.2% | 2.3% | 6.0% |
| GQA128 mixed text | 43.0% | 26.3% | 4.7% | 18.4% | 2.6% | 5.0% |

The mixed MHA64 trace spent 9.126 ms of summed kernel time in an 8.472 ms
span, with 0.731 ms of overlap and 0.077 ms of gaps. The graph has 206
kernels versus 194 on the slower on-chip schedule. The short prequant
trace had 4.682 ms without a kernel between first and last launch in ordinary
compiled execution and 0.064 ms on replay. The profiler also adds CPU cost.
There were no steady-state memcpy or device allocation API calls in these
two ranges. The explicit end synchronization is part of the trace harness.
Graph replay consolidates submission. It leaves the kernels and their global
memory operations intact.

### Counter check

Nsight Compute on the mixed MHA64 stack, outside graph capture, with normal
cache contents and clocks. Representative launches only. Tensor activity
uses active SM cycles, DRAM throughput uses elapsed cycles, and L2 traffic
counts repeated accesses. None of these measures useful model FLOPs.

| Kernel | Tensor pipe | DRAM throughput | L2 MB |
|---|---:|---:|---:|
| Gate/up on-chip | 3.7% | 1.2% | 599 |
| Gate/up prequant | 26.3% | 4.7% | 334 |
| Prequant derivative | 11.7% | 20.2% | 533 |
| Quad backward quantizer | 0% | 79.9% | 208 |
| Packed attention forward | 45.8% | 7.2% | 452 |
| Packed attention backward | 28.2% | 14.2% | 1225 |
| Output projection dgrad with delta | 82.3% | 56.3% | 274 |

The slow fused gate is far from exhausting DRAM or tensor throughput.
Quantization inside each tile duplicates operand work. Changing the schedule
also changes the GEMM implementation, so the A/B measures their combined
effect. The quad quantizer is the clear bandwidth target. Both packed
attention kernels use 255 registers per thread in this trace. Their low
active warp percentages and repeated L2 traffic justify a scheduling and
reuse experiment. These counters do not identify a unique stall cause.

## What survives forward?

For four mixed-image MHA64 blocks the eager saved-tensor audit found
461.5 MiB of unique storage, excluding weights, input, offsets and RoPE
tables. The compiled forward retained 477.5 MiB above warm baseline
including its 16 MiB return. The audit groups by underlying allocation,
so a view contributes only once.

| State | MiB across four blocks | What can change |
|---|---:|---|
| BF16 block inputs, residuals and normalized activations | 240 | Recompute normalization from the retained residual and statistics, or prepare packed projection inputs if their backward accepts them |
| MXFP8 Q, K, V and scale bytes | 99 | Q/K and V consumers already share packed values. Check scale indexing costs before compacting the repeated square codes |
| BF16 attention output O | 64 | Three consumers need a coordinated format change |
| MXFP8 gated product | 49.5 | Eliminate by recomputing, or consume it without a full BF16 temporary |
| LayerNorm, Q/K inverse RMS and attention statistics | 9 | Keep the reductions in FP32 |

The hidden product is 24 MiB per layer in BF16 or 12.375 MiB in MXFP8.
Recomputation retains zero bytes for that product. The measured difference
from recompute grows with depth. The 12-layer timings are unpaired checks.

| Mixed MHA64 | Live after forward MiB | Peak train MiB | Replay ms |
|---|---:|---:|---:|
| 4 blocks, recompute | 428.0 | 533.0 | 8.890 |
| 4 blocks, saved | 477.5 | 570.1 | 8.743 |
| 12 blocks, recompute | 1284.0 | 1389.0 | 25.262 |
| 12 blocks, saved | 1432.5 | 1525.1 | 24.735 |

Inspecting the Inductor wrapper showed three distinct Q/K/V GEMMs,
logical flattening of O, reuse of dead V storage for the projection output
and reuse of K storage for the next normalized input. In this graph the
first output projection used `mm` and the next three used `addmm` with
the residual. Some residual adds were already fused into LayerNorm.
Replacing these with independent allocations or an unconditional copy
would lose existing savings. Activation state must survive every outstanding
forward. Only dead temporaries or stream-ordered scratch can share a buffer.

## Can attention write MXFP8 directly for the output projection?

**Implemented as an opt-in mode.** See the [native projection](native_output.md)
and [corrected reference](output.md).
The baseline [projected attention](../../rtx/_qk_mxfp8_projected.py)
writes BF16 O and performs a BF16 projection. Backward also reads O for
`dW = dY.T @ O` and the per-head softmax correction
`delta = sum(O * decoded_dO)`. The [dO producer](../../rtx/kernels/qk_mxfp8_projection.py)
already emits square-scaled dO, computes delta and initializes FP32 dQ.
Changing only the attention store would break this contract.

For [16,384, 512] O per layer, MXFP8 rows take 8.25 MiB versus 16 MiB
for BF16. A four-bit residual brings it to 12.25 MiB. Across four layers
those options save 31 or 15 MiB of retained O **if BF16 O can die**.
One BF16 store plus three BF16 reads represents 64 MiB of logical traffic
per layer. With direct packed consumers the corresponding ideal is 33 MiB.
Cache reuse, correction reads, conversion and register costs determine the
real gain. A separate full decode could erase it.

### Local precision experiment

Capture actual O and upstream dY at each layer of the synthetic stack.
Round BF16 O in rows of 32 features to E4M3 with a power-of-two scale.
For the second arm add a signed 4-bit correction in sixteenths of the
decoded E4M3 spacing, then round back to BF16. Hold dY and W fixed,
use BF16 projection and dW GEMMs, and recompute delta through RTX's
square dO producer. Values are median relative L2 over four layers.

| Case | Storage simulation | O | Projected output | dW | Delta |
|---|---|---:|---:|---:|---:|
| Image MHA64 | MXFP8 | 2.661% | 2.671% | 2.605% | 2.669% |
| Image MHA64 | MXFP8 + 4 bits | 0.116% | 0.208% | 0.276% | 0.116% |
| Image MHA128 | MXFP8 | 2.660% | 2.669% | 2.621% | 2.670% |
| Image MHA128 | MXFP8 + 4 bits | 0.116% | 0.208% | 0.297% | 0.116% |
| Text GQA128 | MXFP8 | 2.588% | 2.599% | 2.489% | 2.556% |
| Text GQA128 | MXFP8 + 4 bits | 0.112% | 0.202% | 0.290% | 0.111% |

These are sensitivity probes on a rounded BF16 output. The correction is
simulated in floating point. No packed O epilogue, quantized W, changed
forward distribution, optimizer or convergence result is implied. A kernel
that packs directly from FP32 must be checked separately. A native MXFP8
GEMM using only the main payload would **not** receive the accuracy benefit
of the correction. It needs a correction term or a decoded BF16 consumer.

The four mixed-image output projection GEMMs accounted for 0.298 ms
including three residual adds. Their weight gradients took about 0.161 ms
including split-K reductions. Even halving the forward GEMMs would save
about 0.15 ms before packing costs on this 8.47 ms timeline. Treat packed
O primarily as a memory experiment. Screen these designs in order.

1. **Saved-only O.** Keep BF16 forward. Pack O while its projection tile
   is read, with one owner per output element. Fuse decode into delta and a
   tiled BF16 dW consumer. Start with the four-bit correction and keep the
   plain MXFP8 option explicit. This preserves forward arithmetic.
2. **Packed producer and consumer.** Emit O in the attention epilogue,
   preserving head and sequence boundaries. Feed a mixed-input output
   GEMM directly. Feature-axis scales suit forward. Native MXFP8 dW reduces
   over tokens and requires different scales. Compare transpose-compatible
   square scales with local reblocking or BF16 dW. Account for weight
   packing and the residual add. Keep dQ accumulation FP32.
3. **Keep the existing handoff** if throughput loses, memory is not limiting
   or matched AdamW updates are unstable. Compare local errors, full-stack
   gradients, update norms and training loss at multiple seeds.

## Work order for optimization

| Priority | Redundancy or limit | First experiment |
|---|---|---|
| 1. MLP scheduling and backward | Saving avoids product recomputation but still rebuilds gate/up. Explicit hidden decode takes 0.132 ms and materializes 24 MiB per layer. The quad quantizer takes 0.347 ms across four layers, partly overlapped. | Make prequant a measured anchor. Compare recompute and saved plans at the actual depth and memory budget. Decode and repack the saved product in the token-axis dW quantizer. Try emitting both derivative layouts from recomputation. Keep a serial control to check lost overlap. |
| 2. Attention backward | At 4K and 8K the packed backward alone dominates. Its pressure is much larger than the V packing pass. | Compare query/key tile reuse, work order, dQ atomic traffic and bounded partial reductions with fixed FP32 accumulation. Use small counters to isolate which improves. Avoid quadratic scratch. |
| 3. QKV and residuals | Three GEMMs reread the same normalized input. Backward computes three input contributions. Mixed D128 spends 35% on projections. | Compare grouped projections and a shared dX reduction. Preserve optimizer-visible weight identities. Test a combined QKV layout with strided consumers, accounting for buffer pinning and any contiguous copies. Screen recomputing normalized X before saving another packed copy. |
| 4. Saved O and output projection | O stays live through dW and delta. The current output projection already absorbs some residuals. | Run the saved-only and direct-packed experiments above. Require a measured memory or throughput benefit at fixed quality. |
| 5. Graphs and scratch | Submission dominates short prequant runs. The mixed-image benefit is small. GPU workspaces internal to saved MLP calls limit Inductor reuse. | Warm shape buckets outside capture, update offsets in place, and compare automatic versus manual graph ownership. Expose prepared temporary buffers to Inductor. Reuse by last use and stream ordering. Test skipped backward, two live forwards, changed packs and graph teardown. |

The V pack alone cost 0.022 ms across four layers. Q/K preparation cost
0.093 ms. Fusing those stores into projection epilogues is lower priority.
Square scales span multiple tokens and have to reset at ragged boundaries.
A tile must own all contributing values before writing the scale.

## Reproduction and limits

[Driver](../../benchmarks/profile_transformer_stack.py) · [Trace reducer](../../benchmarks/analyze_transformer_stack.py) · [21 runs](runs.json.gz) · [12 timelines](timelines.json.gz) · [Counters](counters.json)

Use one fresh process per case on an idle GPU. The default pack is mixed
images. `--prequant` changes the three MLP backends. `--compare prequant`
starts on-chip. `--compare recompute` starts with an MXFP8 save.
Use `--paired` to compare submission modes, `--audit` for just the storage
and O checks, or omit them for the ordinary sweep. The driver prints the
two joint medians and writes raw samples in ms. Example commands follow.

```bash
python -m benchmarks.profile_transformer_stack --compare prequant --output switch.json
python -m benchmarks.profile_transformer_stack --prequant --compare recompute --output save.json
python -m benchmarks.profile_transformer_stack --prequant --paired --pack small --output short.json
python -m benchmarks.profile_transformer_stack --prequant --depth 12 --output deep.json
python -m benchmarks.profile_transformer_stack --prequant --pack text --causal --kv 2 --d 128 --output text.json
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o stack \
  python -m benchmarks.profile_transformer_stack --trace --prequant
python -m benchmarks.analyze_transformer_stack stack.sqlite > timeline.json
ncu --profile-from-start off --clock-control none --cache-control none --launch-count 15 \
  --kernel-name 'regex:PrequantGLUKernel|RecomputeDerivative|^packed_backward|^packed_forward|MXFP8BackwardQuadQuantKernel|^_projection_dgrad|DequantizeHidden' \
  --metrics gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed \
  --csv --page raw --export prepared python -m benchmarks.profile_transformer_stack --counters --prequant
```

Driver 595.112.07, Nsight Systems 2025.6.3 and Compute CLI 2026.2.1.
Clocks and cache were uncontrolled. Kernel percentages are diagnostic.
`prequant`, `short-pre`, `flat-pre`, `long-pre`, `outlier`, `wide`,
`decoder-pre` and `text-pre` are the timing rows. The O table uses
`graph-pre`, `wide` and `text-pre`. The two original baseline runs
`images` and `text` include an initial BF16-dO approximation and a separate
corrected audit. Use `o_rounding` for the actual decoded-dO experiment.

All 21 runs matched compiled forward outputs exactly on graph replay
before and after negating X. The largest single gradient relative L2 in
these checks was 7.86%. The checks screen for stale values and gross errors.
MXFP8 and atomic accumulation make individual gradient comparisons noisy.
On GPU 1, over 12 pairs, the median worst-tensor error was 2.22% between
on-chip repeats, 1.86% between prequant repeats and 2.21% across schedules.
For saved versus recompute it was 2.03%, 2.18% and 1.88% respectively.
Forward outputs matched in all paired checks. The O simulation deliberately
holds the incoming gradient fixed to avoid this source of variation.

Measurements used isolated source copies based on `249d1ca` plus the saved
activation work. [Primary source hashes](tree-sha256.json) cover the first
stack runs. [Final hashes](final-sha256.json) cover the 8K outlier and
12-layer runs after separating the CPU plan-token path from automatic graph
capture. All timed cases use fixed schedules. No change to default precision,
external baseline claim or new model training is part of this study.
