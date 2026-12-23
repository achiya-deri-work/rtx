# Tuning one repeated training block

The default `refinement="selective"` keeps the attention winner and compares one FFN winner for each storage or fusion recipe. A single recipe skips whole-block search, including for routed experts. Use `refinement="full"` for extra schedule comparisons within a recipe. Warm the returned plan before capture so any shared expert is prepared. See [five-model qualification and tradeoffs](block_qualification.md).

`rtx.tune_transformer_block` compares schedules in a compiled forward and backward pass. Use it once per representative packed training shape before compiling a stack. It implements this pre-norm block with BF16 residuals and FP32 RMSNorm.

```python
s = x + attention(pre_norm(x.float()).bfloat16(), **tables)
y = s + ffn(mid_norm(s.float()).bfloat16())
```

## Usage

```python
import torch
import rtx

policy = rtx.AutotunePolicy.preset(
    "balanced", allow_bf16_dw=False, finalist_rounds=2,
    allow_saved_mxfp8=True, allow_residual_fusion=True,
    max_extra_saved_bytes=128 << 20,
)
# Use one representative layer and a real packed batch.
plan = rtx.tune_transformer_block(
    x, attention, ffn, pre_norm, mid_norm, depth=8, tuning_policy=policy,
    autotune_cache_dir=".rtx-cache", **tables,
)
print(plan.recipe, plan.attention.name, plan.extra_saved_bytes)

def block(x, attention, ffn, pre_norm, mid_norm, tables):
    return plan(x, attention, ffn, pre_norm, mid_norm, **tables)

compiled = torch.compile(
    block, fullgraph=True, dynamic=False,
    options={"triton.cudagraphs": False, "emulate_precision_casts": True},
)
y = compiled(x, attention, ffn, pre_norm, mid_norm, tables)
```

- Use a contiguous CUDA BF16 `x` shaped `[tokens, width]` requiring gradients, fully trainable weights on the same GPU, and two affine FP32 `torch.nn.RMSNorm` layers with explicit epsilon. Run outside autocast. The compiler options preserve the rounded skip addition before the second normalization. Use an outer CUDA graph after warmup.
- Use `rtx.MXFP8Attention` self-attention. Supply int32 CUDA `cu_seqlens`, integer `max_seqlen` and, for RoPE, constant `sin` and `cos` in `tables`. Projection precision and output storage come from the module. The explicit plan overrides automatic dispatch for this call.
- For dense blocks use an unpinned `rtx.MXFP8MLP` with SiLU, equal input and output widths, and recompute as the starting policy. The plan calls the functional MLP with its chosen schedule. The fused choice also applies the second RMSNorm internally. Module forward hooks on those replaced operations will not run.
- For `rtx.BalancedMoE(backend="mxfp8")`, the packed tokens form one routing pool. The plan can pin a forward schedule locally to protect hard routing. Standalone calls retain the module settings. The plan searches routed expert schedules within the independently selected training state. Configure the modules with matching tuning options and cache directory. The dense saved-activation and fusion switches do not alter MoE storage.
- Share the callable across compatible layers with the same geometry, gradients, precision, normalization and routing settings. The plan contains no parameters. Call preflight again for a different training recipe, pack distribution or number of repeated layers. The initial cache identity includes the actual packed offsets. Forward calls use the normal attention bucket guards without reading offset values on the CPU.

## What the budget covers

The default extra budget is zero and both dense permissions default to false. Saved MXFP8 and checkpointed residual fusion are separate, mutually exclusive alternatives. The saved product costs `tokens * ceil(hidden / 32) * 33 * depth` bytes, including scale codes and padding. Over-budget saved candidates skip component tuning. Each compiled challenger is also charged the positive change in live CUDA allocation after forward, multiplied by depth. The larger of the two charges must fit. Savings cannot buy a different precision.

This bounds estimated extra forward storage relative to the independently tuned block for a stack whose layers are all live at backward entry. Temporary workspaces, allocator reserve, trial graphs and optimizer state need separate headroom. Run preflight without concurrent allocations in the same process. Reusing a plan for a deeper stack requires a new budget calculation.

## Search and qualification

Full refinement keeps the independently selected schedule and up to two measured alternatives per component or dense storage option. An older MLP winner without alternatives can use its shape default as a challenger. The block search compares FFNs, then attention, and revisits coordinates when the other selection changes. It stops after two sweeps or `max_block_trials` unique challengers (default 12, maximum 20). By default the component budgets are separate and there is no block wall deadline.

Pass a positive finite `max_preflight_seconds` to limit admission of optional work. The clock covers lookup, component tuning, compilation and block search. Attention and FFN searches each receive at most one third of that amount per search, capped at the policy limit. Reduced budgets use a separate cache directory. The router and shared experts still use their module policies. Required initialization and admitted trials finish even when they run long. If time runs out before refinement, the independent schedules remain usable. The [P4 measurements](preflight_budget.md) show the quality cost of a short budget.

With `cache_behavior="reuse"`, a later preflight can extend the trial limit using a separate progress record. This requires the same component shortlist, policy, workload and device. Matching timing losses can be skipped. Prior promotions reuse timing only after a fresh capture, memory check and numerical checks. An interrupted search never publishes a completed block winner. Use `refine` for new comparisons. MoE plans still check hard routing during lookup. Warm the actual compiled forward and backward before CUDA graph capture.

For MoE, preflight compares the expert set of every real token with tuning disabled on the supplied batch and a seeded second input. When assignments change, the plan restores the seed attention, affinity and forward transport, then checks both batches again with the selected backward and dispatch schedules. A remaining assignment mismatch falls back to the seed. The repaired plan must also pass compiled output and per-tensor gradient checks on both inputs at 1% relative L2. Only successful comparisons are cached under `transformer_route_check`. Cache hits repeat the assignment probes. Use `cache_behavior="refine"` to repeat the gradient checks too. Weights and input values are outside the cache key. These sampled checks cannot guarantee identical decisions after training changes the weights or on every other batch.

For whole-block search, each challenger must match the original output, input gradient and every parameter gradient to 1% relative L2 on two graph replays with different inputs. For depth greater than one, a winning residual fusion must also pass the same tolerance in a compiled graph applying the block twice with shared weights. This checks the boundary where compiler fusion can change rounding. Four balanced timing groups must favor promotion. Small gains require a second round with more replays and a margin of at least 0.5%. The block winner and timing evidence live in the separate `transformer_block` cache family. Explicit block tuning leaves standalone module dispatch unchanged.

## Reproduction

These historical runs use full refinement. Run these commands on an idle RTX 5090. Use one directory per model. The verification processes fail on a block cache miss. The optional dense-only stack check runs five input batches through two independently initialized layers.

```bash
python -m benchmarks.refine_transformer_block dense512 autotune_logs/block/dense512
python -m benchmarks.refine_transformer_block dense512 autotune_logs/block/dense512 --verify
python -m benchmarks.refine_transformer_block dense512 autotune_logs/block/dense512 --check-stack
```

The [model suite](model_autotune.md) defines dense512, dense1024, moe512, moe768 and moe1b. Pass `--budget-mib 512` to both commands for the larger budget. Verification compares the original independent schedules with the returned plan using the same weights, inputs, gradients and compile settings. It repeats the comparison with new random inputs and upstream gradients, then times ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups.

## RTX 5090 results

Two local RTX 5090s ran separate cases with Torch 2.15.0+cu132. Each comparison used one GPU. Times are milliseconds per compiled, graph-replayed block including backward. They exclude optimizer, embeddings, classifier, tuning and compilation. Both arms used BF16 attention projections, MXFP8 attention and MXFP8 FFNs with BF16 dW trials disabled. MoE timings include routing and any shared experts.

| Model | Budget MiB | Challengers | Selected change | Independent ms | Refined ms | Paired speedup |
|---|---:|---:|---|---:|---:|---:|
| dense512 | 0 | 7 | Unchanged | 0.3691 | 0.3696 | 0.999× |
| dense512 | 128 | 12 | Saved MXFP8 and attention backward 31 | 0.3690 | 0.3512 | 1.051× |
| dense1024 | 128 | 7 | Unchanged | 2.8503 | 2.8476 | 1.001× |
| dense1024 | 512 | 10 | Saved MXFP8 | 2.8512 | 2.5520 | 1.118× |
| moe512 | 128 | 6 | Attention forward 8 | 1.1047 | 1.0991 | 1.006× |
| moe768 | 128 | 4 | Unchanged | 8.1831 | 8.1946 | 0.999× |
| moe1b | 128 | 4 | Unchanged | 13.0585 | 13.0513 | 1.000× |

The main gain was storage selection. At width 512 the tuner charged 24.75 MiB over eight layers. At width 1024 it charged 272.25 MiB over twelve layers. For the latter, the fresh verification process measured a 284.25 MiB increase when scaling its single-block live allocation by twelve. Leave headroom for differences in allocation and graph layout. The packed MoE gain was marginal. Both larger MoEs rejected the alternate expert schedules.

The initial isolated dense1024 residual fusion measured 1.041×, but the two-layer check with independent weights raised the aggregate gradient difference to 1.70%. Across five input batches the worst individual gradient reached 8.74%. The automatic two-block guard caught all three fused candidates with 2.32% maximum relative L2 error on the shared-weight check. The table excludes these unsafe promotions. The explicit fusion API is unchanged.

Both selected dense MXFP8 storage plans passed the two-layer check with independent weights on five batches each. Maximum relative L2 across individual tensors was 0.129% for dense512 and 0.172% for dense1024.

Every fresh process reused the selected plan. Forward output matched exactly in all seven compiled comparisons, including after changing inputs and upstream gradients. The largest aggregate relative L2 parameter gradient difference was 0.00374%. These synthetic tests measure block behavior. They provide no convergence evidence. See [timing groups and decision records](transformer_autotuning.json).
