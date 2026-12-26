# MXFP8 GLU MLP

The native on-chip configuration implements a two-device-kernel forward.
Autotuning also explores execution families with separate operand quantization;
two launches are not a universal contract. **Qualification is in progress;
this is not yet a production performance recommendation.**

## Public contract

For the experimental dense SwiGLU path that retains both gate and up, see
[saved preactivations, tuning and measurements](mxfp8_saved_swiglu.md).

`backward_state="recompute"` is the default throughout this guide.
The constructor also defaults to `autotune="off"`. For repeated training
use `autotune="balanced"` or calibrate with `autotune_` before compiling.
The [matched training measurements](transformer_stack/mlp_defaults.md)
compare the current schedule with the previous on-chip default and compiled BF16.

With tuning off, both `rtx.MXFP8MLP` and `rtx.mxfp8_mlp` choose a static
schedule when you omit `config`. MXFP8 SwiGLU training with recomputation
or a [saved MXFP8 product](transformer_stack/projected_cute.md) prepares
operands once per projection when the flattened token count is at least
2,048, all three widths are at least 256, and these four dimensions are
multiples of 128. RTX checks the kernel constraints before using TMA stores
and split FP32 weight gradients. Each split reduction can use up to 16 MiB
of temporary FP32 partials. The choice requires no timing or device query.
The saved MXFP8 path requires a trainable down weight and requests fused
reblocking for its gradient where supported. This keeps the same saved
product and scales. Inference, other activations, saved BF16 products
and smaller or irregular shapes
retain their prior schedules. Pass `config=rtx.MXFP8MLPConfig()` for the
original on-chip schedule. Automatic searches retain their original anchor.

`"mxfp8"` retains the forward product and its scales for the down weight
gradient. `"bf16"` retains the decoded product. Both still recompute
gate and up for their derivatives. See the [storage trade-offs and matched
training study](saved_glu/README.md) for selective precision and tuning limits.

## Pre-norm SwiGLU

Pass the activation before RMSNorm and the affine vector to either
`MXFP8MLP.forward` or `rtx.mxfp8_mlp`. The caller owns the affine parameter. Existing checkpoint keys
and calls without normalization are unchanged.

```python
norm = torch.nn.RMSNorm(768, eps=1e-5, device="cuda", dtype=torch.float32)
mlp = rtx.MXFP8MLP(768, 1536, device="cuda")

def sublayer(x):
    return x + mlp(x, norm_weight=norm.weight, norm_eps=norm.eps,
                   norm_policy="checkpointed")

compiled = torch.compile(sublayer, fullgraph=True, dynamic=False)
```

| `norm_policy` | RMSNorm writes | Gate/up input | Retained normalized activation |
|---|---|---|---|
| `"standard"` (default) | BF16 | Packed by the MLP | BF16 |
| `"dual"` | BF16 and MXFP8 | Packed by RMSNorm | BF16 |
| `"checkpointed"` | MXFP8 | Packed by RMSNorm | None |
| `"checkpointed_fused"` | MXFP8 | Packed by RMSNorm | None |

All four save the original input and one FP32 inverse RMS per row for
backward. Checkpointed mode reconstructs a temporary BF16 activation from
those values and the affine vector. It preserves the usual gate/up and
down gradient arithmetic. The output is BF16. The hidden product still
uses `backward_state="recompute"`.

Use contiguous BF16 activations and projection weights and a contiguous
BF16 or FP32 affine vector of length K. The producer supports positive
widths up to 4,096 divisible by 32 and at most 2³¹ input elements. The
MLP schedule must also accept the shape. Set a positive `norm_eps`
(default 1e-5). The CuTe producer processes one row per warp with
`norm_warps` of 1, 2, 4 (default) or 8 per CTA.

Use `"checkpointed_fused"` with aligned prepared joint backward schedules
such as the shape default at 16,384 × 768 with hidden width 1536. It packs
the reconstructed values directly for gate replay and dW in one pass with
separate block scales along each axis. Incompatible schedules raise.
Partial gradient requests can still reconstruct a dense BF16 intermediate.

Set `norm_warps="auto"` to time all four packing layouts independently for
forward and fused reconstruction. This checks byte parity, caches the warp
count per shape, device and producer in memory, and leaves the storage policy
unchanged. Warm both directions before CUDA graph capture.

For a static SM12x MXFP8 SwiGLU schedule, use
`autotune="off"` and omit `config` for shape-aware defaults, or supply a
prequantized gate configuration with row-major, infinity-rounded scales.
For automatic tuning, bind the pre-norm plan explicitly before compilation.
The search compares warp counts and eligible GEMM schedules over complete
training graphs. Its cache separates residual mode, storage policy, shape,
affine dtype and epsilon. Bound ordinary MLP plans do not cover this path.

```python
mlp = rtx.MXFP8MLP(512, 1536, device="cuda", autotune="balanced")
norm = torch.nn.RMSNorm(512, device="cuda", dtype=torch.float32, eps=1e-5)
options = dict(norm_weight=norm.weight, norm_policy="checkpointed_fused")
# branch and skip are contiguous BF16 activations of the same shape.
mlp.autotune_norm_(branch, residual=skip, **options)
out, summed = mlp(branch, residual=skip, **options)
next_hidden = summed + out
```

Passing `residual` fuses the BF16 addition with RMSNorm and input packing.
The returned sum is also the input saved for the normalization derivative.
Both operands receive gradients through the sum and the normalized branch.
Without `residual`, the return value remains the single MLP output.
The [measurements and limitations](transformer_stack/rms_mlp.md) cover
two widths and a 307M packed encoder.

Training tunes the selected storage mode. First-hit and offline searches
keep recompute, BF16-saved and MXFP8-saved measurements separate. Inference
uses the existing forward search. The tuner never increases saved activation
memory by changing storage mode. For graph replay, tune the actual shape
before compiling the stack.

```python
layer = rtx.MXFP8MLP(512, 768, device="cuda", backward_state="mxfp8")
layer.autotune_(x, measurement_mode="outer_capture",
                tuning_policy=rtx.AutotunePolicy(max_trials=8, allow_bf16_dw=False))
```

With all three gradients requested, `MXFP8MLPConfig(saved_reblock=True)`
decodes the saved product in registers, rounds it to BF16 and requantizes
it in groups of 32 tokens for down dW. Another set of thread blocks prepares
the transposed upstream gradient in the same launch. The consumer uses its
ordinary MXFP8 operands and reduction. This needs M divisible by 32,
H and O divisible by 128, a decomposed down dW and matching row-major
or MMA128 FP32 quantizers with infinity rounding. A native split reduction
can write the final zero groups straight into its padded workspace.
Other schedules fall back to separate decode.

For this reblocking step, `saved_reblock_warps=0` keeps the shared-memory
kernel. Values 4 and 8 request a register transpose with that many warps
per block. Misaligned inputs fall back to the shared-memory implementation.
The tuner can compare both paths. On the [RTX 5090 test cases](cute49/README.md)
the register transpose helped large dense layers and lost on small experts.

For saved MXFP8 training the tuner also tries `saved_gate_quant=True`
with reblocking. The gate/up derivative kernel rounds each value to BF16
in shared memory and packs it twice with independent scales across features
and across tokens. The dX and dW consumers keep disjoint buffers and run
on separate streams. The path needs prequantized recomputation, an exchange
epilogue, compatible FP32 quantizers and a tile that covers the last native
scale group. Ineligible cases retain the separate derivative. Both switches
default to false for fixed plans. The saved MXFP8 tuning cache has a new
recipe revision. Previously exported fixed plans retain their semantics.
See the [paired packed ViT measurements](transformer_stack/packed_swiglu.md)
for timing and memory results.

For aligned saved MXFP8 training, `saved_vector_pack="gate"` pairs
the transposes for gate dX and dW. The `"both"` schedule also prepares
both orientations of dY for the down projection from a single read.
The default `"none"` keeps existing fixed plans compatible. The tuner
can compare these schedules without changing the saved state or trial
budget. See the [shared expert results](sparse_shared_pack.md).

`autotune="balanced"` measures the runtime-selected path by default.
Set `measurement_mode="outer_capture"` when the caller measures a compiled
CUDA graph. For implicit SwiGLU training schedules the first qualification
uses the same shape-aware incumbent as `autotune="off"`. Explicit schedules
remain the user's anchor. The timing modes use different cache keys. The host plan
handoff stays outside automatic graph capture. A warmed fixed schedule can
run under manual CUDA graph capture. Preflight export, bound plans and
private replay require recomputation. See the [paired stack results](transformer_stack/saved_mlp.md)
for the difference between direct selection and tuning for replay.

See [coverage-first MLP autotuning](mxfp8_mlp_autotuning_coverage.md) for search
controls, benchmark contracts and how to audit what was actually explored.
For first-use effort, cache controls and the current qualification boundaries, see
[first-hit autotuning](first_hit_autotuning.md).

### CUDA graph ownership

RTX does not internally call `torch.compile` to stitch selected MLP kernels.
Compile the surrounding model yourself. With `triton.cudagraphs=True`, the
first-hit MLP captures a cached kernel-only forward sequence and a separate
backward sequence after warmup. The CPU selection-plan handoff stays outside
capture. Private replay stages changing inputs/weights and copies outputs into
independent storage; this costs memory and bandwidth but prevents stale values
and overwritten live outputs. It is not universally faster.

During a warmed manual outer CUDA capture, RTX records the kernel launches
directly: no nested replay and no private staging copies. Capture/warmup must
use the same stream and required forward/backward signatures. Explicit-config
MLPs and linears participate in the outer compiler's graph as before. See the
[execution-plan contract](mlp_first_hit_plan_contract.md) for ownership,
cache limits, qualification and historical measurements.

```python
import torch
import rtx

mlp = rtx.MXFP8MLP(768, 1536, device="cuda", activation="silu")
x = torch.randn(512, 768, device="cuda", dtype=torch.bfloat16,
                requires_grad=True)
example_x = x.detach()
# Optional explicit whole-training tuning, before compilation/capture:
mlp.autotune_(example_x, max_trials=32, time_budget_s=120,
              output_dir="autotune_results/my_mlp")
compiled = torch.compile(mlp, fullgraph=True, dynamic=False)
y = compiled(x)
y.backward(torch.randn_like(y))
```

The functional API is
`rtx.mxfp8_mlp(x, gate_up_weight, down_weight, activation="silu", config=...)`.
X and both weights are contiguous BF16 tensors on SM12x. X is `[..., M, K]`;
weights are `[2H,K]` (gate first, up second) and `[O,H]`. Output is BF16
`[...,M,O]`. O defaults to K in the module. SiLU, exact-erf GELU, and ReLU
are supported. Bias, dropout, residual addition, and higher-order derivatives
are outside this operator. Both parameters use truncated-normal initialization
with std 0.02 and bounds ±0.04. State dicts contain the two BF16 parameters;
tuning configs are explicit hardware/workload policy, not weight tensors.

### Converting an existing GLU MLP

```python
# Source projections implement down(silu(gate(x)) * up(x)).
mlp = rtx.MXFP8MLP.from_linears(
    old_mlp.gate_proj, old_mlp.up_proj, old_mlp.down_proj,
    activation="silu",
)
# Replace the source module in your model, then create a NEW optimizer.
```

This copies weights, not optimizer state or hooks, and leaves the source
modules untouched. All three sources must be bias-free BF16 `nn.Linear`s
on one device with matching training modes. Gate/up become a single packed
parameter, so they must have matching `requires_grad`; down can be frozen
independently. Arbitrary model graphs, adapters, custom forward behavior,
residuals and dropout are not inferred or converted. Exact GELU is supported,
not its tanh approximation. CPU construction/conversion is supported for
loading; actual execution requires an SM12x CUDA GPU.
Inputs must have rank at least two and nonzero dimensions. Ragged dimensions
are supported through logical padding; noncontiguous input/weight tensors are
rejected rather than copied inside the launcher. Noncontiguous upstream
gradients are handled by the compiler-visible backward graph.

### Checkpoints and tuning policies

Inspect the plan in the same gradient context as the call. For automatic
selection, warm the exact shape first. Pass `replay=True` to inspect private
Inductor replay. Saved products always use direct selection. Inspection
reads resident metadata without running search, warming the cache or
loading disk winners. Save the activation and `backward_state` separately.

```python
from pathlib import Path

torch.save(mlp.state_dict(), "mlp_weights.pt")
selected_config, precision, source = mlp.policy_for(example_x, with_source=True)
if source == "initial":
    raise RuntimeError("Warm this shape and execution mode before exporting")
Path("mlp_policy.json").write_text(selected_config.to_json())
policy = rtx.MXFP8MLPConfig.from_json(Path("mlp_policy.json").read_text())
restored = rtx.MXFP8MLP(768, 1536, device="cuda", config=policy, precision=precision)
restored.load_state_dict(torch.load("mlp_weights.pt", weights_only=True))
```

The two-value form `config, precision = mlp.policy_for(x)` remains supported.
For automatic plans, `tuned` and `disk` describe how the resident selection
was obtained. `cache_miss` indicates an initial fallback and `timing_fallback`
indicates inconclusive timing. `initial` means no resident entry, including
after eviction. Fixed policies report `default`, `explicit`, `shape` or `bound`.

During final deployment qualification, an unstable timing can trigger up
to two extra pairs total. Both arms repeat in the same order with longer
timing batches. The original number of valid pairs and the two speedup
thresholds still apply. A noisy challenger that exhausts the retry budget
leaves the verified incumbent in process only. A failed incumbent blocks
promotion. Numerical and execution errors receive no timing retry.

Save architecture/activation alongside the checkpoint in your application.
JSON policies reject stale revisions and unknown top-level fields. A raw
policy is an explicit selection, **not** a device/shape-scoped runtime cache:
retune on another GPU or workload. The benchmark preset loader additionally
checks its device/shape metadata. `autotune_` installs a schedule for the
example shape/device/dtype only, defaults to total training time with all three gradients, and accepts
`phase="forward"` for inference. It never runs from `forward`, including on a
new shape. `eval()` changes neither quantization nor parameter mutability;
use `torch.inference_mode()` when no backward is needed.

### Explicit numerical policies and shape dispatch

`precision="mxfp8"` remains the default numerical recipe. `precision="bf16_gate"`
uses a BF16 gate forward GEMM, MXFP8 up/down, and combined MXFP8 gate/up
backward. Activation/product are FP32, with BF16 projection/hidden boundaries.
This quality recipe materializes transient BF16 tensors; it is **not** the
two-kernel forward described below. `precision="bf16"` is an explicit BF16
projection fallback with the same FP32 activation/product boundaries.
Autotuning never changes precision or the native SiLU arithmetic policy.

```python
mlp = rtx.MXFP8MLP(768, 1536, device="cuda", precision="bf16_gate")
mlp.autotune_(example_x, max_trials=32, time_budget_s=120)
# Optional user-authorized small-shape fallback; not an implicit heuristic:
small_x = torch.empty(8, 768, device="cuda", dtype=torch.bfloat16)
mlp.configure_shape_(small_x, precision="bf16")
compiled = torch.compile(mlp, fullgraph=True, dynamic=False)
```

The map retains at most 128 entries, oldest first, and holds no tensors. Unseen
shapes retain constructor settings. Entries are process-local, not state_dict
state; reinstall on another device and recompile/recapture after mutation.
Use `policy_for(example_x)` to inspect the installed shape configuration and precision.
Persist architecture, activation and precision separately from configuration JSON.

Hybrid/BF16 recomputation uses `checkpoint(use_reentrant=True)`: eager training
supports `loss.backward()`, but not `autograd.grad()` or backward's `inputs=`.
Compiled fullgraph first-order gradients are tested. Higher-order gradients,
export and dynamic=True are not qualified for these added precision paths.
The hybrid uses `gate_prequant` quantizer/GEMM fields for up, `down_quant` and
`down_gemm` for down, and independent `gate_backward`/`down_backward` schedules.
Native-only GLU/recompute fields do not alter its numerical recipe. The MLP
tuner removes inactive native axes for hybrid search and exposes shape-relative
`dw_split_count` independently for both backward projections.

## Native on-chip forward: exactly two device kernels

1. Quantize BF16 X/W on chip to E4M3/E8M0. Compute FP32 gate/up accumulators,
   then `activation(gate)*up` in FP32. Quantize that product directly to
   MXFP8 along H and write only H-width data plus scale bytes to GMEM.
2. Load those MXFP8 data/scales directly, dynamically quantize the BF16 down
   weight on chip, accumulate the down GEMM in FP32, and store BF16 output.

There is one **transient** MXFP8 hidden tensor and its scales between the two
kernels. It is impossible to communicate this result through GMEM without
such storage. There is no 2H projection tensor, BF16 hidden tensor, separate
activation/quantization kernel, or retained hidden tensor in forward.

The optional `down_backend="producer_quantized"` quantizes down weights once
inside kernel 1 and uses the packed GEMM in kernel 2. It allocates transient
packed down weights/scales, refreshed every invocation. It does not cache
weights across optimizer updates.

Experimental `gate_backend="prequant"` uses separately quantized X and gate/up
weights, followed by packed GEMM with the on-chip GLU/MXFP8-output epilogue.
`gate_prequant` controls quantization and GEMM scheduling. This currently
supports `down_backend="onchip"` or `"prequant"`. It adds quantization launches and transient
packed operands but avoids repeatedly quantizing the same inputs per GEMM tile.
It retains the MXFP8 hidden boundary and existing backward recipe; weights are
requantized on every invocation. This family is available to the tuner
and to the aligned training default above.

Prepared forward exposes its output, MXFP8 hidden and typed scratch allocation
to the caller's compiled graph. One private mutation operator performs only
the selected launches; scale-byte reinterpretation is a CuTe pointer/layout
operation, not eager Torch tensor math. Forced, cold-selected and bound paths
use the same implementation and save only the original BF16 operands for
recomputed backward. No private CUDA graph or caller-managed workspace is added.
For short reduction workloads, eight-trial coverage compares on-chip,
gate-only prepared and gate+down prepared forward with matched backward,
including an unsplit direct-dW alternative. This prevents backward variants
from consuming the budget without ever testing another forward family.

Experimental `down_backend="prequant"` quantizes the BF16 down weight once per
invocation in a separate kernel, then consumes the packed MXFP8 hidden directly
with a packed GEMM. `down_quant` and `down_gemm` control this path. It supports
native on-chip and prequantized gate execution, including logical tails. It
requires row-major, infinity-rounded scales. It adds a launch and transient
packed weights/scales, trading these costs against repeated tile-local weight
quantization. Weights are never reused across invocations or optimizer updates.

Packed GEMMs offer three independent output-store schedules:
`epilogue="direct"`, `"tma"` and `"hybrid"`. Pure TMA requires complete output
tiles. Hybrid uses TMA on complete interior tiles and masked direct stores
only on the final M/N boundary tiles, preserving the exact logical tensor
shape without padding or a copy. It requires a 16-byte-aligned BF16 row stride
and at least one interior tile. This applies equally to a standalone MLP and
the ordinary shared MLP inside MoE; sequence boundaries are not inputs to it.
The autotuner compares these stores together with legal tile/buffer and dW
partition recipes. Split FP32 dW workspace outputs still require direct stores.
This **hybrid output-store schedule** is unrelated to the hybrid-precision
MLP recipe described above and does not change activation or gradient precision.
See [qualification and limitations](mxfp8_hybrid_tails_20261119.md).

First-hit complete backward proposals derive transpose-quantizer row tiles
from each actually transposed operand extent. Half-aligned widths can therefore
use legal 32/64-row tiles instead of being rejected by a fixed 128-row seed;
row-oriented token counts do not constrain those transpose tiles. This is
layout/coverage work, not an explicit BF16 transpose copy or a precision change.
MLP winner revision 48 invalidates older results that omitted this family.
See the [fresh progressive 8/16-trial qualification](mxfp8_moe_iteration2_20261119.md).

Experimental `gate_backend="cooperative_prequant"` instead quantizes X, gate/up
weights, and down weights once across a cooperatively launched grid. A grid
barrier precedes packed GEMM tiles within that same kernel. This requires
`down_backend="producer_quantized"`, K divisible by 32, complete M/N output
tiles (partial tiles are rejected after a ragged hang), and legal resident-grid
resources. It has **two compute kernels plus one CUDA memset graph node** to
initialize a private barrier counter; it is not a two-device-operation path.
It adds transient packed operands and is not enabled by default. All setup
costs are included in end-to-end tuning. No eager Torch numerical operations
are used in these launchers.

With recomputation, autograd saves **only X, gate_up_weight, and down_weight**, by reference through
`save_for_backward`. This preserves normal PyTorch version-counter checks.
The hidden data and scales are not returned as autograd auxiliaries, saved in
context, or used by backward. Allocator/graph pools may retain storage capacity;
that is different from keeping a saved activation tensor.

## Backward: full recomputation

Let `G,U = MX(X,W_gu)`, `A=activation(G)`, and `Hq=Q(A*U)`. Quantization uses
the library's straight-through convention: block-scale selection and rounding
do not have differentiable scale parameters. Each backward GEMM independently
quantizes along its own reduction dimension; forward scale blocks cannot just
be transposed and reused for a different reduction axis.

The default `backward_recompute="joint"` schedule is:

1. Compute `dH = MX(dY, W_down.T)`. This needs no hidden activation.
2. Recompute G/U once on chip, and immediately form
   `dG=dH*U*activation'(G)` and `dU=dH*activation(G)` in FP32. Store their BF16
   derivatives in packed gate/up order. In the same kernel, quantize `A*U`
   exactly as in forward, decode the rounded MXFP8 values, and emit a temporary
   BF16 Hq for dW-down. Do not store G/U themselves. Derivatives and Hq occupy
   independently contiguous, 16-byte-aligned regions of one allocation.
3. Compute `dW_down = MX(dY.T, Hq.T)`,
   `dX = MX([dG,dU], W_gu.T)`, and
   `dW_gu = MX([dG,dU].T, X.T)`, as needed.

The alternative `backward_recompute="two_pass"` first recomputes packed Hq,
decodes it in a separate kernel, computes the down backward, and recomputes
G/U again to form the GLU derivatives. This recomputes gate/up **twice in
backward**, but retains the existing jointly scheduled down-backward path.
Both schedules are autotuner choices; neither retains forward hidden state.
Independently, `recompute_backend="prequant"` quantizes the recomputed gate/up
operands once and runs a packed GEMM with the same fused derivative epilogue.
This adds a backward quantizer launch and permits a separate recompute GEMM
configuration. `backward_overlap=True` overlaps dW-down with the independent
gate/up backward branch when all three gradients are requested; selective
partial-gradient paths retain their existing dependency-aware schedule.
Backward temporaries exist only during backward. dW reductions use the existing
FP32-accumulating MXFP8 backward implementations, including their split-reduction
choices, and round gradients to BF16 at their public boundary. A mathematically
exact FP32 gradient of the quantized forward is not claimed; the operational
reference includes these independently quantized backward GEMMs.

Partial gradients skip unneeded GEMMs. The joint path avoids the first hidden
recomputation for input-only gradients, although its derivative epilogue still
emits the unused hidden values. Down-weight-only gradients use only hidden
recomputation and dW-down. Noncontiguous dY is made contiguous in
the compiler-visible backward graph, not inside a hidden eager helper.

## Search space and compilation

`MXFP8MLPConfig` exposes `gate_up`, `down`, `gate_backward`, `down_backward`,
`backward_recompute`, `backward_overlap`, `recompute_backend`, and `recompute`.
Forward alternatives have independent `gate_backend`, `gate_prequant`,
`cooperative_ctas_per_sm`, `down_backend`, `down_quant`, and `down_gemm` policies.
Gate/up inherits the CTA-local GLU choices. Down currently supports scalar
transport with 16/32/64/128-bit weight loads and direct packed activation
staging; pretending TMA/cp.async already supports
the mixed input types would be incorrect. Other implemented projection
coordinates remain searchable. Both full backward config spaces are available.
Illegal combinations are rejected before compilation.

Derivative transport is also searchable: `glu_grad_load` selects interleaved
loads, register prefetch, or cooperative shared-memory staging;
`glu_grad_store` selects direct or coalesced exchange stores. Shared-gradient
loads cannot overlap the store-exchange scratch lifetime. The two-pass or
fragment-register paths use direct transport where the exchange workspace
does not exist. Geometry and transport winners are measured, not assumed.

`gate_up.glu_silu_math` controls SiLU arithmetic consistently across forward
and all recompute backends: `division` retains the original evaluation;
`shared_reciprocal` shares a correctly rounded FP32 reciprocal;
`approx_reciprocal` uses native `rcp.approx.f32` without flush-to-zero. The last
option is an explicit approximation, not an accuracy-neutral rewrite. GELU
and ReLU are unchanged. The tuner applies its independent numerical gate to
each choice. `glu_hidden_decode="bf16x2"` uses native packed reconstruction
instead of separate FP32 decode/multiply operations; exhaustive finite
E4M3/E8M0 tests verify the final BF16 result, including extreme scales.

Policies can be saved using `config.to_dict()` and restored with
`rtx.MXFP8MLPConfig.from_dict(...)`. Stale schema revisions are rejected.
Policies do not belong in model tensor state and are not portable performance
guarantees across shapes or GPUs.

## Reproduce the target-shape result

See [historical measurements and qualification](mxfp8_mlp_history.md).

## Qualification and remaining release gates

Long/narrow training search includes [balanced backward partitions](balanced_backward.md),
independent projection splits and compound geometry proposals. They compete
with existing recompute preparation and overlap choices using complete-MLP cost.

See [historical measurements and qualification](mxfp8_mlp_history.md).
# Joint recomputation output storage

`MXFP8MLPConfig.joint_output_storage` accepts `"packed"` (default) or
`"separate"`. It applies only when `recompute_backend="prequant"` and
`backward_recompute="joint"`; it is inactive for on-chip and two-pass
recomputation. Both choices use the same quantization/numerical recipe.

```python
from dataclasses import replace
config = replace(config, recompute_backend="prequant",
                 backward_recompute="joint", joint_output_storage="separate")
```

Separate output buffers let serial selected backward release reconstructed
hidden after down-weight backward without retaining it through gate backward.
Overlapping backward must retain its inputs through the stream join. This is
not a promise of lower steady-state memory or faster execution: on the recorded
5070 Ti M11712/K256/H768/O256 case, separate storage lowers cold peak by
17.69 MiB but increases warm mix peak by 0.31 MiB, with neutral paired latency.
The training autotuner exposes `joint_output_storage`; forward schedule identity
ignores it, and packed configuration serialization remains backward-compatible.
Use [replacement-level qualification](mlp_replacement_comparison.md) to measure
the tradeoff on your workload. Local research artifacts are not distributed.

## Recompute gradient quantization (opt-in)

`MXFP8MLPConfig.hidden_quantization` is also `"separate"` by default.
`"recompute"` additionally emits the reconstructed hidden operand directly into
down-dW's existing FP8 buffers, avoiding its BF16 global output and separate
quantizer. It requires `gradient_quantization="recompute"`, all three gradients,
M divisible by 32, FP32 or FP32-packed hidden decode, and a decomposed down-dW
with separate row-major quantizers and matching scale rounding. Supported
`(quant_math, quant_amax)` pairs are `("fp32", "fp32")` and
`("bf16x2", "bf16_bits")`; the resolved policy is preserved, not substituted.
Partial
gradient requests retain the existing paths. Forward rounding and independent
leading-axis down-dW scales are preserved; this is not forward-scale reuse.

The autotuner exposes `hidden_quantization` and a compound
`hidden_quantization_path` move to couple the required layouts and launches.
It does not silently change quantizer arithmetic; incompatible policies are
rejected. This optional path needs shape-specific complete latency and memory
qualification; fewer intermediates alone do not guarantee lower peak memory.

`MXFP8MLPConfig.gradient_quantization` is `"separate"` by default. The optional
`"recompute"` path emits row-quantized FP8 gate gradients and E8M0 scales from
the recompute epilogue directly into existing dX runner scratch, skipping its
standalone quantizer. It still rounds derivatives to BF16 first. Gate-weight
dW retains those BF16 values and independent leading-axis quantization.

Requirements: joint prequantized recompute, exchange gradient stores, separate
hidden storage, H divisible by 32, no backward overlap, serial dX-first and
per-matmul execution. Gate dX must use separate row-major quantization with
either supported policy pair above,
with scale rounding matching recompute. Ordinary shape/transport legality
still applies. Both X and gate-weight gradients must be requested to activate
it; partial requests retain the original paths. Public compiled and selected
execution are supported, without new hidden CUDA graphs or eager tensor math.
Both backward operand policies specialize the fused compilation cache key.
Activation/gating and forward hidden rounding remain unchanged; BF16x2 applies
only after derivative/hidden operands have already been rounded to BF16.

The autotuner exposes `gradient_quantization` and a compound
`gradient_quantization_path` move selecting structural prerequisites without
changing quantizer arithmetic. Training identity includes the choice; forward
identity ignores it. Default serialization remains compatible. Opt into an
explicit compatible configuration with
`replace(config, gradient_quantization="recompute")`; incompatible training
configurations fail rather than silently changing their schedule.

`gradient_quantization="recompute_both"` additionally emits the independent
token-axis derivative quantization for gate dW. It requires
`hidden_quantization="recompute"`, M divisible by 32, separate row-major
gate-dW quantization and disjoint gate operand storage. It preserves BF16
derivative rounding but neither writes nor allocates a BF16 derivative tensor
on the all-gradient path. Partial-gradient requests keep the existing paths.
The shared tuner compares both shared-memory layouts via
`gradient_transpose_path`; it does not force the new path or a winning tile.
Existing tile, load, pipeline, scale-owner and buffering controls still apply.
Graph-based MLP measurements use a bounded, approximately 200 ms warmup before
samples; search namespace 44 invalidates earlier measurement/search evidence.
See [long/narrow qualification](long_narrow_qualification_20261108.md) for
matched previous/current 5090 results and laptop tradeoffs.

This is not a new default. At M11712/256/768/256, the recorded selected-direct
comparison gains about 1.2% F+B, with unchanged warm peak/residency but
16.85 MiB higher cold peak. The compiler-visible combined operator can retain
temporaries longer than the selected launcher: these memory numbers are not
a guarantee for every execution mode. Requalify startup and the complete
workload before deployment using [replacement-level qualification](mlp_replacement_comparison.md).
