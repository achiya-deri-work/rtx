# Optimizer-owned training weights

Experimental on one SM120 GPU. Pass a **model** to `rtx.optim.AdamW` or
`rtx.optim.Muon`. Finish device placement, initialization and any model
checkpoint load first. Binding changes the module in place and must happen
before compilation, graph capture or construction of other parameter lists.

```python
import torch
import rtx

model = rtx.NVFP4MLP(512, 1536, device="cuda", dtype=torch.bfloat16)
opt = rtx.optim.AdamW(model, lr=3e-4, autotune="balanced")
x = torch.randn(4096, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
opt.autotune_(lambda: model(x))
print(opt.packed_weights())
print(opt.tuning_results)

run = torch.compile(model, fullgraph=True)
opt.zero_grad(set_to_none=True)
loss = run(x).float().square().mean()
loss.backward()
opt.step()
```

For pre-normalized linears and joint QKV, see [RMSNorm and dual packing](optimizer_prenorm.md).
See [E128 measurements](packed_recovery.md) for timing, limitations and reproduction.

### Optional optimizer settings

* `opt.step(max_grad_norm=1.0)` calculates a global FP32 L2 norm across owned
  and fallback gradients after accumulation. `opt.last_grad_norm` is the
  unclipped scalar on the GPU. The updates apply the common scale without
  modifying gradient buffers. Omit this argument to disable clipping. Avoid
  applying external clipping as well. The precision can differ from clipping
  BF16 gradients in place.
* `rtx.optim.Muon(model, qkv_mode="head")` orthogonalizes each owned Q, K
  and V head separately and uses its logical dimensions for LR adjustment.
  The output projection remains a single matrix. The default `"matrix"`
  preserves full-projection Muon. Restore a checkpoint with the same mode
  and head dimensions. Changing this choice changes the optimization recipe.

Each owned weight has an FP32 master and a BF16 gradient leaf backed by
one scalar. Forward and input-gradient kernels read the packed operands.
Weight gradients use the activation and upstream gradient. The optimizer
refreshes the operands after each update. Multiple microbatches reuse the same
weights until `step()`. Finish all backwards for that update before stepping.

The update currently uses transient BF16 weights for packing. Some writers
also allocate temporary packed buffers. Persistent payloads cost about 2.063
bytes per weight for MXFP8 in both directions, 1.594 for NVFP4 plus MXFP8,
and 1.125 for two NVFP4 directions, excluding outer scales and padding.
The FP32 master, gradients, moments and graph pools are additional. Removing
the resident BF16 matrix alone does not guarantee lower peak memory.

## Coverage and precision

| Trainable module | Default forward weight | Input-gradient weight |
|---|---|---|
| MXFP8Linear, MXFP8MLP with MXFP8 precision, MXFP8GLU with BF16 output | MXFP8 | MXFP8 |
| NVFP4Linear with current or regional scaling, NVFP4MLP | NVFP4 | MXFP8 |
| MXFP8Attention and MXFP8CrossAttention, Q/K/V and output | MXFP8 | MXFP8 |
| BalancedMoE and ConstrainedMoE, mxfp8 | MXFP8 | MXFP8 |
| BalancedMoE and ConstrainedMoE, nvfp4 | NVFP4 routed, MXFP8 shared | MXFP8 |
| nvfp4_situ_eden experts, EdenSiTU, EdenProjection | NVFP4 | NVFP4 |

* Self-attention can pack QKV jointly and cross-attention can pack KV jointly.
  Each projection has its own master and optimizer update. Binding opts into
  quantized projections even if the original attention used BF16 projections.
  Packed attention uses the native attention plan and a transient BF16 attention
  result for O projection. Layer-specific saved-state and fusion choices can
  differ from the unbound model. Include numerical validation when switching.
* Use `weight_storage="auto"` for the table. Overrides for individual matrix
  adapters are `"mxfp8"`, `"nvfp4_mxfp8"` for hybrid and `"nvfp4"` for
  direct NVFP4 in both directions. Routed banks and paired Eden SiTU kernels
  keep their layer recipe. Some rotation recipes transform the packed operand
  during backward. Packing moves out of the microbatch, some transforms remain.
* Use `exclude=("blocks.0", "*.v_proj", "head.weight")` to keep named modules,
  subtrees or weights in their original representation. Keep fused gate/up
  and down groups together. Virtual experts are managed as banks.
  Frozen weights, ordinary torch linears outside attention, routers and norms
  stay outside packed ownership. Excluded and other trainable parameters
  use AdamW with FP32 moments. A BF16 or FP16 fallback parameter also gets
  an FP32 master on its first update. FP32 fallback parameters are already
  their own masters. Exclusion only changes packing and optimizer selection.
* Muon uses batched Newton–Schulz on the logical matrices. Each expert, gate and
  up projection is separate. Defaults include Nesterov, five iterations and
  `adjust_lr_fn="match_rms_adamw"`. Set `adamw_lr` for the fallback group.
  Owned moments use FP32 for both optimizers.

## Expert updates and optional delayed scales

For H128 and H256 with widths 512, 768 and 1024, the standard Muon
recipe now computes the smaller symmetric Gram matrix with CuTe kernels.
Gate and up remain distinct. Down stays in its physical orientation.
Momentum and master weights remain FP32. The BF16 Newton–Schulz
iteration uses all rows and all five steps by default. The final product
applies decay and the update. Other geometries, nonstandard momentum
and disabled Nesterov retain the general implementation.

The default retains each module's scale policy. For homogeneous H128 or H256
SiTU expert pairs, opt into a different quantization recipe with

```python
model = rtx.BalancedMoE(
    768, 128, 128, top_k=4, shared_hidden_features=512,
    backend="nvfp4_situ_eden", situ_rotation_size=16,
    situ_route_gradient="hidden", situ_square_weights=True,
    device="cuda", dtype=torch.bfloat16,
)
opt = rtx.optim.Muon(model, weight_storage="nvfp4", autotune="balanced")
opt.enable_delayed_experts_(grad_norm="auto")
```

Call this once before the first forward, tuning, compilation or capture.
For H256, keep `situ_rotation_size=16` and `situ_route_gradient="hidden"`
and leave `situ_square_weights=False`. H128 uses the square-compatible
layout flag. The delayed writer replaces the quantizer in both cases.
Use the same call before loading an optimizer checkpoint. It selects
independent directional 16-value fits for the two resident layouts on
the 128-panel path. The final Muon product or the fused AdamW update
writes both directly from BF16-rounded register values. The old peak
divided by 768 supplies the current outer factor. One grouped reduction
publishes the next peak for each bank. One flag transfer per step checks
the range. A finite overflow re-encodes just that bank immediately.
Nonfinite weights raise an error and require restoring a checkpoint.
Inspect `opt.expert_repairs` for the number of bank repairs since binding.

### Shared SiTU training

For delayed H256 experts, the tuner can compute both SiTU derivatives in
one pass per 128-channel panel. With one shared SiTU expert, it can also
reuse the forward input codes across branches while keeping each branch's
backward rotation. The shared RHT128 path can prepare both gradient layouts
from one read. Warm each token count with `opt.autotune_` before compilation.
See [expert measurements on packed Edu](edu_expert_reuse.md).

For a D1024 H256 shared SiTU expert with RHT128, opt into row-local
input scaling before the first tuning call.

```python
opt.enable_delayed_experts_(saved_input="token", shared_input="row")
```

This mode packs the shared and routed inputs separately, generates
stochastic scale draws inside the backward kernels and splits long
weight-gradient reductions. Keep the setting fixed on resume. It changes
quantization, the random sequence and reduction order. The measured
speedups apply to the standalone shared expert. Full-model convergence
with this setting remains unverified. It requires the default
`shared_dw="backward"`.

With the default `shared_input="global"`, pass `shared_dw="forward"` in the
same call to `enable_delayed_experts_`. This requires delayed H256 routed
experts and one shared SiTU expert with `situ_shared_rotation_size=128`.
The optimizer prepares the two rotated dW activation operands during the
layer forward. The rotation signs are drawn earlier, so this policy changes
seeded replay. Keep the policy fixed on resume. The default
`shared_dw="backward"` keeps the usual draw order. Both policies can
overlap dW with the input gradient, with separate tuning for each projection.

### Clipping routed gradients

When using `step(max_grad_norm=...)`, the default `grad_norm="auto"`
compares both expert weight-gradient GEMMs plus their FP32 norm against
the regular Torch reduction. It checks the BF16 gradients byte for byte
and requires norm agreement within a relative tolerance of 1e-6 before
timing. The search uses the actual padded capacity, expert geometry and
K tile. Inspect the `grad_norm` entries under each layer's `training`
record in `opt.tuning_results`. Warm each shape with `opt.autotune_`
before compiling. An unwarmed shape under compilation, a cache miss in
cache-only mode or disabled tuning uses the Torch reduction.

Use `grad_norm="torch"` to keep the original reduction order or when
clipping is disabled. Use `"fused"` to skip the search and request the
fused path on eligible banks. Each warp accumulates squares **after**
rounding dW to BF16. FP32 summation order can affect the global clip
factor and subsequent updates. Neither the persistent optimizer state
nor the number of Muon iterations changes.

For reuse, clear gradients with `opt.zero_grad(set_to_none=True)` before
one backward. The two views of each gradient allocation carry the BF16
gradient and FP32 sums. Accumulating, replacing, or modifying a gradient
through ordinary PyTorch operations triggers a full reduction of that
gradient. For manual CUDA writes, changes through `.data`, or external
graph edits that bypass PyTorch version tracking, use `"torch"`.
When capturing forward and backward together, clear gradients to None
inside the capture and replay into the same buffers. Capturing just the
optimizer and accumulating into fixed gradient buffers uses the full
reduction. The partials are transient and excluded from checkpoints.

All routed SiTU banks must have the same shape and participate at each
update. Use the default Muon settings or AdamW with betas (0.9, 0.95)
and epsilon 1e-8. Use `capture_step_()` for graph replay. Calling the
whole delayed step inside another capture would omit the host check.
This option changes quantization and can change training. See the
[replay and encoder measurements](packed_gram.md).

## Tuning and graph capture

See [schedule selection and full encoder measurements](packed_training_qualification.md)
for tested shapes, packing costs and cases where dynamic weights win.

The optimizer tunes supported weight writers once by layout. It checks packed
bytes against the reference. For training, run `opt.autotune_(forward)` in
eager mode for each representative input shape and input gradient requirement.
The closure should return a differentiable tensor and avoid stateful side effects.
It executes a real forward and gradients, preserving RNG and existing gradients.
Eager first use also searches. Compile and capture use warmed choices or seeds.

Options include `off`, `cache`, `quick`, `balanced` (default), `thorough` and
`extensive`. Pass `autotune_cache_dir` to separate campaigns. The optimizer
stores its measurements under the `optimizer/` subdirectory. The precise search
depends on the kernel family. Choices include packing layout, regional
quantization, ping-pong GEMMs, gradient overlap, gate epilogues and expert
schedules. The training search checks outputs and gradients against its seed
and times each phase separately. Close weight-gradient timings get a longer
comparison with the packed input-gradient multiply when its operands are
available. Raising the effort can upgrade cached searches with lower trial
budgets. The weight-gradient search can select a
BF16 product. To disable this option, pass a tuning policy with
`allow_bf16_dw=False`. Use the optimizer warmup for owned layers.

Direct NVFP4 self-attention can combine QKV and cross-attention can
combine KV. Each matrix still has its own gradients and optimizer state.
Select separate projections to preserve the earlier separate stochastic
rounding streams. The tuner checks forward and backward candidates
independently, including large token panels, K traversal and dX/dW
stream ordering. The native MXFP8 prologue retains QK normalization and
RoPE. During explicit warmup Muon also benchmarks symmetric Gram tile
depth, pipeline stages and warp counts on deterministic scratch data
once per eligible shape. It verifies exact BF16 equality before timing
and confirms a proposed improvement against the seed. See
`opt.gram_results` and `opt.tuning_results`.

Muon also records joint update choices in `opt.muon_results`. For batches
of square matrices of width 512, 768 or 1024, it compares symmetric
Gram and polynomial kernels against the full batched Torch solve. That
includes eligible attention output projections for both weight formats.
There is no change to the logical QKV grouping.

With at least two homogeneous delayed NVFP4 or MXFP8 expert pairs, the
optimizer also tries overlapping the next bank's momentum with the
current solve. MXFP8 requires the five-step AdamW RMS matching recipe
for overlap and retains its regular weight publisher. It measures
scratch CUDA graphs for two layer pairs, including the final FP32 update
and publication of both weight orientations. The search varies chunk
size, gate/up splitting, normalization placement, application tiles,
polynomial stages and publication. The overlap schedule is used only
by `capture_step_()`. Eager updates retain serial bank order. Tuning
creates temporary copies of the two pairs' weights, gradients, optimizer
states and outputs. A scratch allocation failure leaves the serial path
available. Schedules are local to the device and are not checkpoint state.

For short runs, use `opt.autotune_(forward, tune_gram=False)` to skip
all three Muon searches. This still tunes layer forward and backward.
Use `autotune="cache"` at binding to replay existing schedules without
searching on a miss.
See the [paired 1B measurements](packed_1b_results/muon_schedule.md)
for the tested shapes, tradeoffs and reproduction commands.

For a static training loop, warm one real update with every owned weight
participating, then call `opt.capture_step_()` with its gradients still present.
Use `opt.zero_grad(set_to_none=False)` thereafter. Keep the same contiguous
gradient buffers and participating weights. Call `opt.release_graph_()` before
changing the captured recipe. AdamW capture requires the default betas and
epsilon and synchronized step counts. Its LR and weight decay can vary.
Muon capture requires fixed hyperparameters. The fallback group runs separately.

### Reusing training scratch for the update

When a separate update graph would exceed the memory budget, pass
`opt.capture_step_(pool=training_graph.pool())` after the first warm step.
Capture both graphs on the same non-default CUDA stream. Keep the training
graph, gradient buffers, and any outputs needed by the optimizer alive.
Replay training followed by the update on that stream, with no concurrent
graph using the pool. Only temporary storage can be reused. Masters, moments,
gradients and packed weights still have independent lifetimes.

The default keeps separate pools.

## Checkpoints and limitations

Save `model.state_dict()` and `opt.state_dict()` together. The model exports
ordinary BF16 weights under their original names. The optimizer checkpoint
retains FP32 masters and moments. On resume, load the unbound model, construct
the same optimizer with the same exclusions and recipes, then load its state.
This rebuilds the packed operands. Version 2 of the experimental checkpoint
format rejects earlier optimizer states that could use BF16 fallback moments. Rewarm before compilation or capture.

Owned parameters must be unique contiguous BF16 CUDA weights with dimensions
divisible by 128 and no pending gradients. Individual kernels impose additional
shape requirements. After binding, **raw .weight values are placeholders**.
Use the bound module or exported state dict. Direct functional reads, moving
or casting the bound model, replacing weights, tied parameters, distributed
sharding, external weight averaging and inference conversion of the bound
instance are unsupported. For deployment load the exported weights into a
fresh model.

## Reproduce the measurements

```bash
PYTHONPATH=. python benchmarks/packed_training_step.py MXFP8Linear NVFP4Linear MXFP8MLP NVFP4MLP attention moe-square moe-mxfp8 moe-nvfp4 --autotune quick --tokens 4096
```

Repeat with `--tokens 8192`. Each comparison starts from identical weights
and uses fixed random BF16 inputs and upstream gradients. The benchmark
interleaves CUDA graph replays and reports medians from 40 samples per side
after warmup. The reference dynamically prepares weights, uses fused PyTorch
AdamW on FP32 masters and copies back to BF16. The packed side captures the
owned update and uses AdamW with FP32 moments and masters for remaining parameters. These are
layer training measurements including optimizer implementation, bank layout
and saved-activation changes. They exclude compilation, cold tuning and the
rest of a training job. They do not measure convergence.

### RTX 5090 sample results

Width 512, MLP hidden width 1536, attention sequences of 512 tokens,
32 experts of width 128, top four and one shared expert of width 512.
Each column compares both paths on the same card. The two token counts ran
on different cards. Speedup is dynamic median divided by packed median.
F+B includes gradient clearing. Total includes F+B and the optimizer step.

| Layer | 4K F+B | 4K total | 8K F+B | 8K total |
|---|---:|---:|---:|---:|
| MXFP8 linear | 1.00× | 1.45× | 1.04× | 1.40× |
| NVFP4 linear | 1.00× | 1.31× | 0.97× | 1.25× |
| MXFP8 MLP | 1.23× | 1.24× | 1.13× | 1.15× |
| NVFP4 MLP | 1.18× | 1.17× | 1.28× | 1.26× |
| MXFP8 attention | 1.37× | 1.32× | 1.35× | 1.32× |
| NVFP4 SiTU square MoE | 1.31× | 1.41× | 1.25× | 1.35× |
| MXFP8 MoE | 1.52× | 1.60× | 1.39× | 1.49× |
| NVFP4 / MXFP8 MoE | 1.42× | 1.44× | 1.32× | 1.37× |

The standalone linears benefit mainly from the update. At 8K, NVFP4 linear
F+B took 3.5% longer. The full update throughput improved by 25%. The highest F+B gains
were in routed MoE and attention. See [individual medians in milliseconds](packed_training.json).

## Optimizer and lifecycle qualification

The 45 focused optimizer and parity tests passed on both Torch 2.14.1+cu132
and 2.15.0+cu132 with CuTe DSL 4.9 on RTX 5090.

The [validation measurements](packed_optimizer_validation.json) cover one
compiled bidirectional block on RTX 5090, Torch 2.15.0+cu132. These runs use
synthetic inputs and upstream gradients. The block combines a BF16 RMSNorm,
MXFP8 attention, a dense NVFP4 SiTU MLP, an eight-expert NVFP4/MXFP8 MoE
with a shared expert, two standalone projections and an excluded MXFP8
projection. It uses width 512, 1,024 tokens per update, gradient clipping,
static CUDA graphs and a scheduled AdamW LR. Muon uses its fixed captured LR.

| Check | AdamW | Muon |
|---|---:|---:|
| Captured updates at sequence lengths 64 and 512 | 1,000 each | 1,000 each |
| Warm live allocation in the original process | 91.95 MiB | 73.95 MiB |
| Live allocation growth from update 10 to 1,000 | 0 bytes | 0 bytes |
| Fresh process at step 500, length 64, recompute through step 1,000 | Exact | Exact |
| Fresh process at step 500, length 512, replay recorded gradients for step 501 | Exact | Exact |

The exact continuation test checks RNG, outputs, gradients, exported weights
and optimizer state at steps 501 and 1,000. The recorded-gradient test checks
the next optimizer update independently of upstream reduction order. Both
check the published operands against a fresh pack of the updated masters.
Memory samples measure synchronized live allocations. The scratch pool,
checkpoint copies and cold startup can raise peak allocation.

**Recomputing the length-512 backward is not bitwise repeatable.** With frozen
weights, unchanged inputs and restored RNG, both the dynamic and packed paths
produced identical outputs and changed QK affine and gain gradients on all
16 repeated backwards. The largest relative L2 changes in the packed path
were 0.00072% for the affine and 0.00095% for gain, measured against the first
backward. On the first recomputed update after resume, the first differing tensor was
the log-gain gradient, with maximum absolute differences of 2.90e-9 for
AdamW and 2.80e-10 for Muon. The native attention kernel adds key-tile contributions to dQ with
unordered FP32 reductions. For length 64 neither path changed any measured
gradient. A new stochastic training trajectory after a restart remains possible
at longer lengths.

### What the tests compare

* The [packing tests](../tests/test_optimizer_packing.py) and
  [reference tests](../tests/test_packed_optimizer_parity.py) cover both
  optimizers. The dynamic MXFP8 linear plus NVFP4 MLP control uses the same
  optimizer math and compares outputs, gradients, clip norms, masters and
  moments exactly for 1, 2, 4 and 8 microbatches. Alternating microbatches
  exercise activation checkpointing.
* The independent PyTorch update comparison splits every routed and shared
  gate/up bank into logical projections. AdamW master absolute error is
  bounded by 2e-7. Moment comparisons use 2e-6 relative and 1e-11 absolute
  tolerances. The Muon check bounds each bank's update L2 difference by
  4% of the PyTorch update norm plus 1e-7, accounting for different BF16
  batched and individual matrix products. This is a tolerance on update
  arithmetic. It does not establish convergence.
* Same-recipe attention compares dynamic QKV and O projection weights with
  the same native attention plan and BF16 attention result. Routed MXFP8
  checks match the gate/up saved-state policy. Changing either precision
  or saved-state policy can alter gradients independently of packing.

### Reproduce the checks

Run in a supported environment with one visible SM120 device. Use a fresh
directory for diagnostics and allow space for three local snapshots per run.

```bash
export PYTHONPATH="$PWD"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_optimizer_packing.py tests/test_packed_optimizer_parity.py
out=$(mktemp -d)
for opt in AdamW Muon; do
    for length in 64 512; do
        for phase in train update; do
            python benchmarks/qualify_packed_training.py --optimizer "$opt" --length "$length" \
                --phase "$phase" --output "$out/$length"
        done
    done
    python benchmarks/qualify_packed_training.py --optimizer "$opt" --length 64 \
        --phase resume --output "$out/64"
done
python benchmarks/packed_attention_replay.py --output "$out/attention.json"
```

Use `--phase resume --length 512` with the corresponding output directory
to diagnose the strict bitwise continuation failure.
