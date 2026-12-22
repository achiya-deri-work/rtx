# Python API map

Prefer `import rtx` and explicit names. Importing is lazy and CPU-safe; native
execution is CUDA-only. [The generated reference](api_reference.md) lists all
top-level exports, callable signatures and locally declared configuration
fields directly from source, including compatibility names. Use the guides
below for semantics rather than treating a signature as a support guarantee.

Native GEMMs require positive flattened M, N and K. Ragged positive extents
are supported through logical padding; empty batches and zero feature extents
are not part of the native contract. The linears are bias-free, so these are
qualified replacements for bias-free `nn.Linear`, not every possible PyTorch
linear input or constructor combination.

## Model and functional entry points

| API | Purpose |
|---|---|
| `flash_attention` | Dense and packed BF16 attention with sinks, native MXFP8 Q/K training and [MXFP8 inference](attention_inference/README.md) on SM120. [Guide](flash_attention.md) |
| `mxfp8_flash_attention` | Packed BF16 Q/K/V to per-head BF16 output with MXFP8 self- or cross-attention training on SM120. [Guide](flash_attention.md#packed-mxfp8-training-with-your-projections) |
| `MXFP8Attention`, `mxfp8_attention`, `MXFP8AttentionConfig` | Packed SM120 self- and cross-attention with BF16 inputs, optional MXFP8 output projection and [cached inference](flash_attention.md#projected-inference-with-cached-kv). [Guide](flash_attention.md#projected-mxfp8-training) |
| `RMSNormRoPEScale`, `qknorm_rope_scale` | Fused Q/K prologue at head widths 32, 64 and 128. Select dense or MXFP8 output at construction. [Guide](qk_prologue.md) |
| `MXFP8Linear`, `mxfp8_linear` | Dynamic/AOT-weight/fully packed MXFP8; [guide](mxfp8_linear.md) |
| `VirtualLayer` | Separate logical 2D Parameters over one zero-copy packed weight; [guide](virtual_layers.md) |
| `BalancedRouter` | Experimental fixed-K/equal-capacity routing metadata, not expert execution; [guide](balanced_router.md) |
| `ConstrainedRouter`, `ConstrainedRouting`, `ConstrainedMoE` | Experimental [variable routes per token with equal expert capacity](moe_precision.md#constrainedmoe) |
| `mxfp8_checkpoint_contexts` | [Selective checkpointing](transformer_stack/training_memory.md) for pre-norm attention and MLP sublayers |
| `BalancedMoE`, `bf16_routed_experts`, `mxfp8_routed_experts`, `nvfp4_routed_experts` | Experimental routed and shared SwiGLU with [recomputation, saved products or saved gate/up inputs](balanced_moe.md#saved-gated-products) |
| `MXFP8MoEConfig`, `MXFP8PreparedMoEConfig` | Independent expert execution, preparation and transport schedules |
| `NVFP4Linear`, `nvfp4_linear` | NVFP4 forward, MXFP8 backward; [guide](nvfp4_linear.md) |
| `quantize_mxfp8`, `quantize_nvfp4` | Explicit BF16-to-packed conversion; [formats](formats.md) |
| `convert_to_mxfp8_training`, `convert_to_nvfp4_training` | Preserve BF16 parameters while replacing linears |
| `quantize_` | In-place selected-module PTQ; always use returned root |
| `NVFP4CalibrationConfig`, `NVFP4CalibrationCollector` | Offline weight calibration and bounded activation moments |
| `calibrate_nvfp4_weight`, `NVFP4SecondMomentCollector` | Lower-level native packed calibration and streaming statistics |
| `rtx.tune_transformer_block`, `TransformerBlockPlan` | [Refine compiled pre-norm training blocks under a saved activation budget](transformer_autotuning.md) |
| `rtx.autotune.tune_mxfp8_attention`, `MXFP8AttentionPlan` | [Share a projected attention plan](attention_autotuning/plans.md#share-a-plan-between-the-function-and-module) between explicit weights and the module. Optional fullgraph calibration. |
| `rtx.autotune.tune_flash_attention` | [Prepare an attention plan](attention_autotuning/plans.md) for BF16, sinks, MXFP8 Q/K or MXFP8 inference before compilation |
| `rtx.autotune.select_accuracy_policy` | Offline full-model policy search with an independent guard |
| `mxfp8_linear_backward` | Advanced explicit dX/dW API; ordinary users use autograd |

The conversion policies are `MXFP8TrainingConfig`, `NVFP4TrainingConfig`,
`MXFP8WeightOnlyConfig`, `NVFP4WeightOnlyConfig`. See
[conversion](model_conversion.md). Functional NVFP4 does **not** accept delayed
history; delayed mode belongs to `NVFP4Linear`.

See [quantization policy](quantization_policy.md) for calibration methods,
per-module overrides and accuracy selection. These never silently change a
training precision policy or run inside compiled forwards.

## Shared frontend controls

| Control | Meaning |
|---|---|
| `autotune` | Search, reuse cache, or use explicit/portable settings |
| `tuning_policy=rtx.AutotunePolicy(...)` | Effort, search, confirmation and cache refinement |
| `autotune_cache_dir` | Durable tuning storage, separate from model checkpoints |
| `config` and family-specific configs | Explicit implementation schedules, advanced and shape-dependent |

| Frontend | Default | First-hit boundary |
|---|---|---|
| `MXFP8Linear`, `NVFP4Linear` | Environment override, otherwise balanced | Forward/backward and operand states have separate contexts |
| `MXFP8GLU` | Off | Balanced search measures inference or a full saved training pair on the configured backend |
| `NVFP4MLP` | Off | SiTU training separates recomputation, saved BF16 and saved MXFP8 products |
| `MXFP8Attention` | Off | Balanced times complete plans on first eager use or across representative packs. Cache mode only reuses winners. [Calibration](attention_autotuning/plans.md) |
| `MXFP8MLP` | Off | Opt-in balanced; automatic selection requires MXFP8 precision |
| `BalancedRouter` | Balanced unless a config is explicit | Training/inference routing contexts; joint forward/backward execution search |
| `BalancedMoE` | Balanced unless an expert config is explicit | Native router for BF16, MXFP8 and NVFP4. Independent MXFP8 routed and shared schedules |

`BalancedMoE` accepts dense `[B,T,D]` with automatic independent pools, or
packed `[N,D]` plus `cu_seqlens`. Its quick/thorough/extensive `autotune`
shorthands normalize to bounded balanced search; other frontends retain their
documented mode sets. Optional `moe.autotune_(x, effort="thorough")` prepares
all components using the same caches, without changing existing gradients.
No routing metadata or scratch management is needed by layer users.

Use [first-hit autotuning](first_hit_autotuning.md) for the example and effort
ladder. `reuse`/`refine` are `cache_behavior` policy values, not `autotune`
modes. `quick`/`thorough`/`extensive` are policy presets, not module modes.
Explicit `autotune_` belongs before compilation/capture; opt-in first-hit
selection works through compilation. Warm required paths before manual capture.

For linears, operand state (dynamic/packed), numerical scaling policy and
backend are independent axes. NVFP4 dynamic scaling defaults to
`jit_row_region`, with explicit `delayed`, `block`, and `current` options.
See family guides for packed-operand and explicit-configuration restrictions.

## Types, configuration and introspection

- `AutotunePolicy`: shared effort, search, confirmation and cache-refinement controls.
- `MXTensor` / `MXFP8Tensor`, `NVFP4Tensor`: TorchAO-backed payload/scale types.
- `LinearOperandState`: dynamic, weight-prequantized, fully-prequantized state.
- `LinearExecutionDecision`: result of linear `.explain(x)`.
- `AutotuneMode`, `LinearBackend`, `MXFP8Backend`, `NVFP4Backend`,
  `NVFP4ScalingMode`: user-facing policy type aliases.
- `MXFP8FwdConfig`, `MXFP8PrequantConfig`, `MXFP8QuantConfig`,
  `MXFP8GemmConfig`: fused/dynamic quantizer and GEMM scheduling.
- `MXFP8WeightPrequantConfig`, `MXFP8FullyPrequantConfig`: inference states.
- `MXFP8BwdConfig`, `MXFP8BwdMatmulConfig`: backward orchestration/matmul policy.
- `NVFP4ScaleConfig`, `NVFP4QuantConfig`, `NVFP4GemmConfig`,
  `NVFP4DynamicConfig`, `NVFP4WeightPrequantConfig`,
  `NVFP4FullyPrequantConfig`: scaling and state-specific scheduling.
- `MXFP8Problem`, `NVFP4Problem`: low-level M/N/K problem descriptors.

Named `DEFAULT_*` exports supply portable seeds, not universal winners. Explicit
configuration changes can alter numerical policy or become illegal for another
shape. Immutable dataclasses and `.rejection(...)` checks support kernel studies;
users normally leave low-level settings unset and use verified selection.

`validate_runtime_environment()` checks the supported dependency contract.
`clear_runtime_caches()` releases process cache ownership after synchronization;
live graphs retain their required resources. It does not delete source datasets
or model checkpoints. Default-mode compilation owns its working set and reuses
compatible scratch automatically. `runtime_memory_report()` exposes accounting;
`ExecutionResources` and `retire_runtime_contexts()` are optional advanced
[ownership and retirement controls](execution_resources.md), not required setup.

## Feature-branch GLU and MLP

`MXFP8GLU` and `mxfp8_glu` support training with `backward_state="bf16"` or
`"mxfp8"`. `mxfp8_glu_packed` remains forward-only. `MXFP8GLUConfig`, `MXFP8GLUGemmConfig`,
`MXFP8GLUPrequantConfig` configure it. The packed function returns a tensor-only
data/scales pair; it is not a BF16 hidden tensor.

`glu_down` takes an existing BF16 gate/up projection and a down weight.
`MXFP8MLP` and `NVFP4MLP` default to recomputation and optionally [save the
gated product](saved_glu/README.md) for the down weight gradient. Public
helpers include `MXFP8MLP.from_linears`, `.autotune_`, and config
`.to_dict/from_dict/to_json/from_json`. Read [MLP limitations](mxfp8_mlp.md).
These feature APIs are explicitly importable but excluded from `rtx.__all__`.

## Subpackages

`rtx.autotune` is the extensible strategy/task/store framework; see its
[reference](../rtx/autotune/README.md). Legacy coordinate-tuner exports remain
directly accessible for compatibility, but are excluded from wildcard exports.
New projects should use the composable interfaces, not depend on private
runtime launchers, `_rtx_*` tensor fields or underscored operator schemas.

`rtx.models` contains the reference decoder, configuration/linear specification,
normalization helpers, attention/MLP layers and causal LM loss. This is an
evaluation scaffold rather than a general transformer framework.
