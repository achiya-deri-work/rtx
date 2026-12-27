# Inference, PTQ, and checkpoints

## Three operand states

| State | X | W | Per-call work | Backward |
|---|---|---|---|---|
| Dynamic | BF16 | BF16 | Quantize both and GEMM | Supported |
| Packed weight | BF16 | Packed | Quantize X and GEMM | Not supported |
| Fully packed | Packed | Packed | GEMM | Not supported |

All return BF16. Dynamic inference is valid: `.eval()` does not imply weight
packing. `WeightOnlyConfig` refers to stored weights, not W8A16/W4A16 arithmetic;
the BF16 X is still quantized for GEMM. Do not infer W4A8 from that API name.

## Choose by measured inference latency

On SM120, use `prepare_linear` for a fixed-shape dynamic RTX projection.
It returns an independent eval snapshot. Its `choice.packed` flag says whether
it kept packed weights or a frozen BF16 weight for dynamic quantization.

```python
import torch
import rtx

policy = rtx.AutotunePolicy.preset("thorough", forward_measurement_mode="cuda_graph")
layer = rtx.NVFP4Linear(1024, 3072, device="cuda", autotune="balanced", tuning_policy=policy).eval()
x = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16)
with rtx.inference(policy=policy) as session:
    projection = session.prepare_linear(layer, x)
    print(projection.choice)
    y = projection(x)
```

The source layer controls dynamic tuning. The session budgets a fresh search
over packed schedules. Setup captures both paths without gradients. It keeps a
packed candidate only if the example output matches exactly and each of four
interleaved timing groups reaches **1.05× dynamic forward**. The reported
`choice.speedup` measures the packed candidate even on rejection and is
`None` if no candidate qualified for timing. This tests warm graph latency on
the current device. Remeasure after changing hardware, weights or shape.

Use contiguous BF16 CUDA inputs with token count, input width and output
width divisible by 128. Leading dimensions can change at constant token count.
The search targets native MMA128 MXFP8 and JIT row-region NVFP4 schedules.
Prepare outside graph capture and compilation, then run under `no_grad` or
`inference_mode`. Keep the source checkpoint and recreate the snapshot after
loading. Explicit `to_quantized_weight()` and whole-model conversion still
force packing. [Shape-by-shape measurements](readme_bench/prepacked.md)

## Convert

For one layer, `MXFP8Linear.from_float(bf16_linear)` creates an inference-only
packed-weight module; it is not the training conversion. For whole models,
use `quantize_` with `MXFP8WeightOnlyConfig` or `NVFP4WeightOnlyConfig`.
Always assign the return value, since the selected root may be replaced.

```python
import torch
import rtx

source = torch.nn.Linear(128, 256, bias=False, device="cuda",
                         dtype=torch.bfloat16).eval()
x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
with torch.inference_mode():
    packed = rtx.MXFP8Linear.from_float(source, autotune="cache")
    y = packed(x)
    xq = rtx.quantize_mxfp8(x)
    yq = packed(xq)
```

No BF16 master weight is kept by the packed module. Keep your source checkpoint
if you will train again or requantize. Standalone packing is explicit setup
work; precompute packed weights outside compiled model execution.

NVFP4 packed weights use current or block scaling. Converting a dynamic
JIT-region/delayed module with `to_quantized_weight()` selects current scaling;
block stays block. Explicit `scaling="block"` packs an outer factor of exactly
one. Fully packed execution consumes the encoded scales. See
[NVFP4Linear](nvfp4_linear.md) for policy overrides.

## Save and restore

Dynamic linears use the ordinary `weight` state-dict key and can share BF16
checkpoints with a matching no-bias architecture. Packed modules use versioned
raw buffers and layout metadata instead. Load packed state into an architecture
constructed in the same packed state, not a fresh dynamic module.

```python
torch.save(packed.state_dict(), "packed_weights.pt")
# Construct a same-shape packed template; its initial quantization is replaced.
with torch.inference_mode():
    restored = rtx.MXFP8Linear.from_float(source, autotune="cache")
restored.load_state_dict(torch.load("packed_weights.pt", weights_only=True))
restored.eval()
```

The application must save architecture, activation choices, scaling policy,
and software provenance separately. Do not assume arbitrary Python module
pickles or private TorchAO tensor attributes are a stable checkpoint format.
Use trusted checkpoints; `weights_only=True` limits object deserialization but
does not establish provenance or make arbitrary artifacts trustworthy.

Packed modules reject training and dtype conversion. Move device only with
`.to(device=...)`; do not cast their byte/scale buffers to BF16. Runtime winners
are not checkpoint weights and should be reselected for the destination GPU.
NVFP4 delayed history is nonpersistent and resets after loading dynamic state.

## Shape and layout

The last dimension is input features; leading dimensions flatten to M and are
restored at output. Positive ragged dimensions use logical padding rather than
an eager BF16 pad. Packed physical storage and its scale layout must match the
kernel ABI; arbitrary packed views, transposes or sharding are not supported
just because the object remains a TorchAO tensor subclass.

Use the public quantizers to construct RTX-compatible tensors. A packed-X /
dynamic-W mixture is not one of the three documented inference states.
See [formats](formats.md) and [checkpoint schema details](runtime_contract.md).

## Deploy

Warm representative shapes, validate outputs on representative data, install
verified device-specific winners, then compile/capture the inference workload.
Keep the original BF16 baseline and report error distributions, not only mean
cosine. Optional [DINOv3 regression](dinov3_regression.md) demonstrates a model
test; its source and weights are external assets, not bundled dependencies.

## Experimental inference snapshots

Use `rtx.inference` to create an eval copy with persistent packed weights for
existing `rtx.MXFP8Linear` and `rtx.NVFP4Linear` modules. The source can stay
in training mode. Prepare the snapshot outside compilation and call it on
representative shapes before CUDA Graph capture.

```python
with rtx.inference(model, cache_dir="./inference_cache") as packed:
    y = packed(x)  # First use tunes each new packed shape.
    z = packed(next_x)

# Reuse the same snapshot as long as its weights are current.
with torch.inference_mode():
    y = packed(x)
```

For ordinary bias-free BF16 linear layers on CUDA, select the format explicitly.
The optional filter uses the same module and qualified name as `rtx.quantize_`.
In mixed models it selects the ordinary linears. Existing RTX linears keep
their format.

```python
with rtx.inference(model, config=rtx.NVFP4WeightOnlyConfig()) as packed:
    y = packed(x)

# Reuse one search policy for multiple snapshots.
policy = rtx.AutotunePolicy.preset("quick")
with rtx.inference(policy=policy) as session:
    packed = session.prepare(model, config=rtx.MXFP8WeightOnlyConfig())
    y = packed(x)
```

When ordinary and RTX projections share names, check the module type in
the filter. This example packs ordinary QKV and output projections in MXFP8
while preserving the format of existing RTX projections. It leaves ordinary
layers outside the filter unchanged.

```python
def attention_linear(layer, name):
    return isinstance(layer, torch.nn.Linear) and name.endswith(
        (".qkv_proj", ".out_proj")
    )

with rtx.inference(cache_dir="./inference_cache") as session:
    packed = session.prepare(
        model, config=rtx.MXFP8WeightOnlyConfig(), filter_fn=attention_linear
    )
    y = packed(x)
```

The [E128 projection comparison](nvfp4_goal/trained_inference/transfer/prefill/e128/projections/README.md)
uses this pattern with prepacked NVFP4 experts.

Default effort is `extensive` with up to 64 trials and a soft 180-second
budget per context. Cached winners use the existing reuse policy. Explicit
packed kernel configs retain precedence. Packing NVFP4 JIT-region or delayed
weights switches to current scaling. Check the numerical effect on your
workload. [First measurements](nvfp4_goal/README.md) separate setup from replay.
[Fresh-process checks](nvfp4_goal/inference_reuse.md) verify that the saved
winner can skip search. Allow time for kernel initialization on a cache hit.

Prepare snapshots before graph capture. Ordinary linears in a snapshot share
one source-release step across the model. For per-layer calibration overrides
or local-Hessian moments, use `rtx.quantize_` on a separate model copy first.
When all timings for a frozen SiTU expert shape are unstable, a verified
initial schedule can run in the current process with a warning. Unstable
timings remain ineligible for winner reuse.

A standalone `rtx.MXFP8Attention` passed to `session.prepare` or directly
to `rtx.inference` uses its own frozen `prepare_inference()` implementation.
It supports reusable memory and decode caches. Its own projection policy
is preserved. The linear search budget does not apply to that snapshot.
Nested MXFP8 attention and PyTorch MultiheadAttention subtrees stay intact
because they access child weights directly. BalancedMoE is preserved except
for the explicit SiTU configuration below.

The snapshot is independent of future training updates. Build another after
loading or updating the source. Retaining both models consumes additional
memory. The remainder of the module tree must support Python deepcopy.
Shared module aliases stay shared. Use this helper for layers invoked through
their forward methods. Custom modules that reach directly into a child
linear's weight need their own packed path. Layer replacements do not migrate
custom hooks.

### Experimental dense SiTU and fixed-scale projections

The [NVFP4 study](nvfp4_goal/README.md) uses a different scaling policy from a general weight-only linear. Wrap existing contiguous BF16 parameters explicitly to retain that policy. The wrappers register the supplied parameters directly, without copying or reinitializing them.

```python
from rtx.experimental_eden_layers import EdenProjection, EdenSiTU

qkv = EdenProjection(qkv_weight)                 # [3D, D] or GQA
out = EdenProjection(output_weight)              # [D, D]
mlp = EdenSiTU(gate_up_weight, down_weight)       # [2H, D], [D, H]

with rtx.inference(cache_dir="./inference_cache") as session:
    qkv_eval = session.prepare(qkv)
    mlp_eval = session.prepare(mlp)
    qkv_values = qkv_eval(x)
    mlp_values = mlp_eval(x)
```

The training functions use 128-aligned dimensions and a multiple of 128 flattened rows. The inference snapshots pad only the last partial tile of rows and return the original leading dimensions. Supply contiguous BF16 inputs on the same SM120 device. Projection outer scales are fixed at 2⁻⁷ for activations and 2⁻¹⁰ for weights. Outliers can clip. Dense SiTU retains its input-dependent row equalizer and 1×16 scales. Snapshots keep packed weights only. Rebuild them after changes to training parameters.

Warm each flattened row count eagerly before capture or compilation. First use compares output tiles, K staging where eligible and the dense TMA and ping-pong gates. Each candidate must reproduce the reference packed result on the tuning input, both eagerly and on replay. Cold compilation takes the reference plan and skips tuning. These wrappers are experimental and leave existing modules and functional calls unchanged.

For these modules, [training schedule selection](nvfp4_goal/training_tuning/README.md) runs separately before compilation. The inference snapshot selects its own forward schedule.

### Frozen SiTU experts

An H128 or H256 `rtx.BalancedMoE` with `backend="nvfp4_situ_eden"`
can be prepared at the root or inside a model. Row-scaled weights retain
the same 1×16 grids at both widths. H128 also supports the 16×16
weight policy with `situ_route_gradient="hidden"`, `situ_rotation_size=16`
and `situ_square_weights=True`. A snapshot also preserves
`situ_fixed_weight_scale=True` when set on that layer. Its routed banks
use the same 2⁻¹⁰ outer multiplier and adaptive 4/6 block scales as
training. The cache distinguishes expert width and scaling policy.
Shared Hadamard width affects backward only.
The snapshot packs the routed and shared expert banks once. It preserves
the router, current per-input scaling, per-sample balance and BF16 output.
It omits the backward activation stores. The H128 square-weight pack
creates only the forward layout, reducing [peak memory during snapshot
construction](nvfp4_goal/h128_refresh/README.md#inference). Shared experts retain their dense
1×16 policy. Other MoE policies and standalone SiTU functions are unchanged.

For models trained with the experimental E128 router, use
[`frozen.router.for_inference(batch_size)`](nvfp4_goal/masked_e128/depth8/restart/layer/README.md#smaller-inference-batches)
to select a fixed batch of 512-token sequences. Assign the returned copy to
the frozen layer before warmup. Its 16-sequence balancing pools preserve the
training policy. Smaller batches share one pool.

Call the prepared module eagerly on representative inputs before compiling
or capturing. By default the first eager call times up to nine routed plans under
the session's forward budget. The TMA, ping-pong and
[register gate](nvfp4_goal/gate_exchange/README.md) share one packed weight layout.
For full, aligned routing the tuner compares packed gather and direct scatter
with either per-route or grouped scale writes. Padded shapes retain three gather plans.
For H128, model width up to 1,024, at most eight routes and at most 16 slots
per expert, the tuner can also try two 16-row schedules. They read packed
token rows directly from the route assignments and keep the same weight
snapshot. These shapes use a new tuning key. On [two E128 checkpoints](nvfp4_goal/trained_inference/transfer/prefill/e128/short/README.md)
they increased complete prefill throughput by 3.95–5.58% at 128 and 512 tokens.

At 17–48 slots with the same H128, width and routing limits, the tuner
can try [two or three 16-row stripes](nvfp4_goal/stripes/README.md) per
expert. This schedule uses four gate warps per block. The prior TMA,
register and ping-pong plans remain available. Only these newly eligible
pools need a new routed search. Existing snapshots need no repacking.
On the two E128 checkpoints this increased full prefill throughput by
4.04–4.16% for a pool of two 512-token sequences.

For the same H128 limits and up to 48 slots, a pool of at most 512 tokens
whose size is not divisible by 128 can also try a [direct input pack](nvfp4_goal/stripes/direct/README.md).
It pads only the packed operands and uses one warp per gate block. This
adds a search key only for eligible pools. A selected direct pack can also
feed all shared experts when input reuse wins.

For square H128 weights, `rtx.inference(moe, tune_inline_situ=True)` adds
[on-chip input packing](nvfp4_goal/quant_prep/inline_gate/tuning/README.md)
to the same routed budget. It requires D512, D768 or D1024, at most eight
routes and 1–64 slots per expert. Above 512 tokens the row count must
be divisible by 128. Up to eight extra schedules vary tile dimensions,
warps and shared-memory buffers. The first plan stays unchanged, so use
at least two trials. Only eligible opted-in pools get a separate cache key.
When an inline plan wins and `tune_shared_input=True`, the reuse
search compares independent preparation with a consumer of the shared
pack (short wide through 48 slots, TMA above that). At 128-aligned
token counts up to 1,024 it can try three more [combined schedules](nvfp4_goal/quant_prep/inline_gate/prefill/README.md).
One passes the shared row scales to the fused expert kernel. Two pass
the packed input itself using one or two shared-memory buffers. The
tuner measures the routed and shared outputs together with four
calls per CUDA Graph replay and checks exact equality to independent
preparation. The session's forward budget caps this search.

The router retains explicit configuration and tuning opt-outs. An
automatically tuned router uses the session budget. The shared experts
reuse the dense SiTU search, with up to eight gate, output tile and K-stage
combinations per flattened token count. Routing capacity and sequence
boundaries do not affect their dense inputs. Identically shaped shared
experts use one decision, and a compatible packed dense SiTU winner can
satisfy this search. This adds a separate first-use budget when the shared
shape is new. A cold compiled shape uses a legal seed plan, so
warm it eagerly first to use the tuner. Prepare outside CUDA Graph capture.

For NVFP4 SiTU MoE with shared experts, `rtx.inference(tune_shared_input=True)`
adds a search after choosing the routed and shared kernels. Without
inline tuning, it times up to two ways of preparing the input with
the same routing assignments. Both can reuse row scales. Gather can also reuse packed
values. Each candidate must match the separate path exactly in eager
execution and CUDA Graph replay. This optional search uses a separate
forward budget per new shape and plan combination. The default and
unwarmed compiled calls prepare the inputs separately.
On [two trained E128 checkpoints](nvfp4_goal/trained_inference/transfer/prefill/e128/README.md),
the selected reuse path increased full-model prefill throughput by
0.63–1.64% with identical compiled validation scores.

```python
with rtx.inference(moe, cache_dir="./inference_cache") as packed:
    packed(x, cu_seqlens=cu)
    run = torch.compile(packed, fullgraph=True, dynamic=False)
    y = run(x, cu_seqlens=cu)
```

Use the source checkpoint to create a fresh snapshot after updates.
[Measured inference costs and limits](nvfp4_goal/frozen.md) include
the router and shared expert separately from the fixed-route benchmark.

In inference mode, compatible hard routing plans on the same device and
stream can reuse compiled Inductor functions while the plans are alive.
Each layer retains its own conditional CUDA graph and workspace.
[First-call measurements](nvfp4_goal/trained_inference/transfer/prefill/banks/README.md#reusing-compiled-routing-code)
cover six identical routing configurations in one process.
