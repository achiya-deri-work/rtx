# Changelog

All notable public API and dataset-schema changes are recorded here. This
project follows semantic versioning while it is in active alpha development.

## Unreleased

- Add [sliding windows](docs/flash_attention.md#sliding-window-mxfp8-attention)
  to CuTe MXFP8 attention. Packed training and inference skip out-of-window
  tiles. Prepared causal inference can roll a bounded KV cache.

- Add [SM120 ping-pong GEMM candidates](docs/cute49/pingpong.md) for
  MXFP8 and NVFP4 linears, SwiGLU and packed experts, including unsplit
  MXFP8 gradients. Saved-product training can also tune the transpose
  used to prepare weight gradients.

- Tune prepacked H256 SiTU experts and add two optional
  [shared training policies](docs/packed_training.md#shared-situ-training)
  to `enable_delayed_experts_`. Use `shared_input="row"` for one-pass
  D1024 input scaling or `shared_dw="forward"` for early dW preparation.
  Both change seeded replay. The default keeps global input scaling
  and prepares dW in backward.

- Move both CUDA 13.2 environments to CuTe DSL 4.9.0 and separate
  autotuning results and compiled attention objects by compiler.
  [Migration notes](docs/installation.md#requirements)

- Extend [packed MXFP8 attention](docs/flash_attention.md#projected-mxfp8-training)
  to 4, 8, 12, 16, 24 and 32 query heads with any positive KV divisor.
  Add CuTe projected self- and cross-attention, bounded quick tuning,
  optional compiled object reuse and new saved SwiGLU defaults.
  [Workloads and restrictions](docs/transformer_stack/cute_packed.md)

- Extend [lossless FP32 scratch compression](docs/fa4_midrange_training_5070.md)
  to selected packed causal backward workloads on 36-SM SM120 GPUs.
  Add a supplemental midrange benchmark and a [profiling guide](docs/fa4_workload_profiles_5070.md).

- Compare two native tile layouts early in [MXFP8 backward tuning](docs/balanced_backward.md)
  for 128×128 weight gradients with at least 32,768 tokens.

- Tune MXFP8 SwiGLU training with both gate gradient layouts produced
  during recomputation. Support saved products with 32-token alignment.
  [Packed ViT results and reproduction](docs/transformer_stack/packed_swiglu.md)

- Add [BalancedMoE activation storage options](docs/balanced_moe.md#saved-gated-products)
  for routed and shared experts. Extend native assignment and repair
  selection across supported [router shapes](docs/balanced_router.md#assignment-and-repair-selection).

- Add [MXFP8Attention](docs/flash_attention.md#projected-mxfp8-training) for
  self- and cross-attention, prepared inference with reusable KV, and
  experimental MXFP8 projection gradients. BF16 remains the default for
  projection gradients. [Qualification results](docs/transformer_stack/unified.md)

- Add optional [native MXFP8 output projection](docs/transformer_stack/native_output.md)
  with row-packed attention outputs and a budgeted backward decode plan.

- Add opt-in four-bit corrections for packed MXFP8 attention output.
  The output projection, its weight gradient and attention backward read
  this representation directly. Both storage modes support a fused
  residual add. [Training step measurements](docs/transformer_stack/output.md)

- Add opt-in saved BF16 and MXFP8 activation training for the standalone
  GLU and gated MLPs. Add `rtx.glu_down` for existing gate/up projections.
  Tune saved-product preparation separately for each storage policy.
  [Training and memory results](docs/saved_glu/README.md)

- Offer combined QKV projections and long bidirectional backward schedules
  in the packed MXFP8 attention tuner. Write dV directly to the combined
  projection gradient. Support `checkpoint_norm` for caller-owned input
  LayerNorm and RMSNorm. [Measurements](docs/transformer_stack/direct_qkv.md)

- Add `rtx.flash_attention` for BF16 dense and packed SM120 training with
  optional fixed-zero and differentiable per-query zero-value sinks.
  Recompute centered sink gradients to preserve weak contributions and ties
  under large common logit offsets. Speed up long sink training with a joint
  score/derivative reduction and fused dQ/dK/dV computation.
  [API and benchmark results](docs/flash_attention.md)

- Target PyTorch 2.15.0+cu132 by default and 2.14.1+cu132 as the alternate.
  The last checkout with the 2.12.1/2.13.0 runtime pins is `dd4568a`.

- Fit implicit fused MXFP8 consumer register budgets to the selected warp layout.
  Restore legal three-role preparation candidates and early MoE coverage for
  forward transport, warp transpose, packed active prefixes and recomputation.
  Preserve early MLP comparisons of dW partitions and fused gradient
  preparation. Reuse eligible cuBLAS challenger timings on budget refinement.
  Advance the fused forward, operand preparation, MLP and MoE tuning revisions.

- Fix the long-reduction MXFP8 dW scale-transport cliff on half-aligned token
  counts. Native TMA scales can use a zero-filled final packed tile without
  padding BF16 inputs. Reach this transport and alternative split counts in
  light backward autotuning while retaining FP32 partials/reduction and
  row-major/fused fallbacks. Backward search revision 32, frontend 7.

- Add a public-API BalancedMoE training example and application-side review:
  checkpoint/optimizer restoration, fresh-process tuning-cache reuse, packed
  inputs and standard module workflows. Document the unresolved cold
  inference-mode tuning and BF16-autocast integration failures in the README.

- Consolidate BalancedMoE layer usage: dense independent `[B,T,D]` pools,
  simple effort aliases, optional all-component `autotune_`, concise repr and
  standard reset without changing optimizer/state-dict identities. Preserve
  packed and advanced APIs. Fix zero-copy virtual weights under compiled
  no-grad/inference and frozen-weight input-gradient execution.

- Integrate optional flat-router sharded FP32 columns and warp rows into
  source-safe first-hit/cache/backward execution. Cover them early in bounded
  progressive search and add coupled transport proposals to the shared UCB
  orchestration. Keep packed-pool choices independent. Stabilize selected-
  softmax adjoints for nearly constant upstreams without hiding Torch work
  inside custom launch operations; retain strict independent FP64 gates.

- Fix shared-MLP tuning identities that treated unused on-chip gate tiles as
  distinct prepared programs. Retain active on-chip settings and shared SiLU
  policy; revision 50 separates corrected evidence and runtime winner keys.
  Verify collapsed aliases through compiled output/all-gradient equivalence.

- Add adapter-owned execution-region openings and protected candidate-pool
  representatives, with shape/SM-driven flat-router coverage. Named effort
  presets use progressive/mixed search; direct policy construction retains
  legacy defaults. Add retrieval-only/ranker-only ablations, normalized donor
  IDs, portable feature cleanup and timing-eligible bandit rewards. Learned
  artifacts remain opt-in; record matched whole-MoE HOME evidence separately
  from BF16 comparisons.

- Add reusable MoE shape/input/packing profiling with residual per-context
  results and CSV/Parquet analysis. Document 45-context qualification, stronger
  BF16 compaction controls, conditional-graph trace limitations and scalar
  router-gradient sensitivity. Production kernels/defaults are unchanged.

- Add optional fragment-owned forward GLU quantization and paired-orientation
  backward weight preparation to the composable MoE search. Preserve exact
  bytes/gradients and compiler-visible allocation; retain slower split-warp
  recomputation as experimental rather than forcing it into light tuning.
  Fix shared/general MLP complete backward seeds for half-aligned transpose
  extents; qualify fresh progressive 8/16-trial searches. Invalidate stale
  winners through MoE revision 13/portfolio 23 and MLP revision 48.

- Add optional shared-panel unsplit expert dW, independent route-adjoint tiles
  and paired upstream loads, with bounded first-hit search proposals and
  revision-safe cache identities. Retain indexed in-GEMM quantization as an
  experimental negative result, not a default. Validate explicit policies
  before scratch allocation, reject unsupported singleton TMA dimensions,
  and preserve deterministic FP32/BF16 numerical contracts.

- Add autotunable common MXFP8 hybrid output stores: TMA for complete interior
  tiles and masked direct stores only at boundaries, including persistent
  output-buffer draining. Expose store geometry/buffering in bounded MLP/MoE
  first-hit proposals; preserve numerical policies and compiler-visible memory.
  Qualify 8/16/32-trial searches, paired SGD updates, and three-SKU tail tests;
  retain unstable laptop timings without promoting them as performance wins.

- Fix VirtualLayer compiler/autotuner storage extents using a zero-copy,
  non-persistent full-span alias; preserve independent logical parameters,
  state-dict keys and one physical allocation. Make collection supervision
  abort entire owned process groups on sticky CUDA faults, even after an inner
  autotuner swallows them. Add guarded completion/source identities and
  quarantine-aware audit/offline ingestion; preserve contaminated evidence.

- Integrate bounded compiler-visible router-affinity layout selection, optional
  K32/K64 expert weight-gradient schedules and packed per-pool persistent
  Sinkhorn with staged fallback. Keep negative timing controls and independent
  gradient/graph/memory checks. Correct offline MoE shape grouping, contextual
  similarity and flat/named device aliases; add balanced progressive study and
  CSV/Parquet candidate-budget diagnostics. No learned prior is enabled by default.

- Add optional persistent small-pool Sinkhorn, retired-TMA-operand joint
  recompute schedules, and device-side packed expert active-prefix execution.
  Preserve FP32 activation/reductions, independent MXFP8 scale groups,
  compiler-visible allocations and legacy defaults. Qualify numerical/graph
  behavior and matched HOME GPU0 timings, retaining negative controls.
  Protect legal new execution families in actual bounded first-hit trials;
  preserve progressive 8-to-16 resumption and caller workspace-free APIs.
  Rebase compact recompute recipes on measured traffic-policy incumbents;
  qualify additive routing/recompute gains through the ordinary compiled MoE
  and paired persistent-winner loading, rather than adding isolated speedups.

- Add experimental packed `cu_seqlens` to BalancedRouter/BalancedMoE: independent
  sequence-local Sinkhorn/QB/repair, GPU-only hot boundaries, shared expert GEMM
  batches and 32-aligned per-sequence expert reduction blocks. Integrate shared
  bounded UCB first-hit selection, length-profile residuals and separate packed
  expert cache identity. Preserve flat-pool behavior when offsets are omitted.
  Add optional register-resident warp Sinkhorn rows and exact bounded-cache
  QB column selection to shared tuning, with column-grid coverage seeds and
  CTA/workspace model features. Preserve legacy routing tokens and invalidate
  packed timing winners through revision-2/source identities. Add independent
  packed expert oracles, compiled optimizer/replay checks and matched saved/
  checkpointed BF16 profiling tools.
  Tighten static packed workspace bounds without boundary readbacks, and fuse
  affinity finiteness checking into the existing packing launch instead of
  a full-score reduction. Preserve NaN/Inf rejection and graph-replay reset.

- Add optional stable CuTe router metadata and its FP32 saved-softmax adjoint,
  plus exact register-cached/early-exit segmented quota-selection templates.
  Expose all geometry/backend choices to shared UCB tuning; routing revision 2
  now measures metadata and its adjoint as part of the objective. Preserve
  legacy execution-token decoding without reusing incompatible timing winners.
  Fix stale source counters in target quota packing, including severe valid
  imbalance and E>M primitive cases. Add whole-MoE checkpointed-BF16 comparisons
  with actual backward, exact assignment identities and all-Parameter checks.

- Make fixed/bound BalancedRouter Sinkhorn workspaces and hard-schedule outputs
  compiler-visible, with launch-only mutation operations, immutable saved
  backward policies and a shape-local cold-to-hot selection transition.
  Preserve FP32 saved-state Sinkhorn and exact GPU-controlled balance repair;
  keep conditional graph state in bounded automatic stream-local owners.
  Expose optional exact warp-local QB row selection for E<=128 in the shared
  autotuner. Promote legal derivative-quantization fusion proposals early for
  already-prequantized MLP incumbents, retaining existing timing caches and
  numerical policies rather than forcing a retune.

- Move bound BalancedMoE expert allocation/views outside the launch-only
  mutation op, with typed liveness-planned scratch and immutable backward
  selections. Transition real-input first-hit tuning to an ordinary compiled
  hot path. Add autotunable original-token input quantization/reuse and compact
  capacity seeds that preserve aligned dW TMA stores; report host, GPU and
  measured traffic effects separately.

- Add experimental `BalancedRouter`: FP32 sigmoid affinities, native saved-state
  Sinkhorn forward/backward, detached GPU-controlled fixed-K QB/repair and
  differentiable mixture weights. Preserve dummy padding and exact scheduled
  capacity without a caller workspace/prepare API. CuTe radix/direct quota and
  quantile kernels use cuda-python graph control, not NVCC/CUB production builds.
  Integrate bounded shared UCB tuning, residual journals and revision-safe
  first-hit winners.

- Add experimental MXFP8 `BalancedMoE`, separate optimizer-visible expert banks,
  one ordinary shared SwiGLU, grouped forward/recomputed backward and a real
  H=128 on-chip MXFP8 hidden handoff with autotunable down buffering. Integrate
  shared UCB/residual/winner infrastructure, first-hit fullgraph checks and
  independent numerical/memory tests. Expert performance is not yet competitive
  with compiled batched BF16; NVFP4 experts remain out of scope.

- Add quantize-once grouped MXFP8 experts with fused multi-operand preparation,
  coalesced logical-transpose quantization, native-scale TMA candidates and
  optional joint hidden/both-gradient-orientation recomputation. Keep all
  implementation families in shared UCB tuning, with a stage-aware local arm,
  independent numerical gates after fast replay, and bounded automatic scratch.
  Add independently selectable cooperative operand loads, asynchronous batched
  BF16 TMA output stores and expert-local physical capacity padding; preserve
  progressive 8-to-16-trial resumption. Start new MoE schedules from prepared
  execution instead of the slower initial fused-quantization baseline.
  Expose batch-aware quantizer grids with exact-byte equivalence tests; retain
  standalone-grid scheduling when it measures faster.

- Add `VirtualLayer`: named, independent 2D projection Parameters for Muon,
  backed by a contiguous physical allocation and a differentiable zero-copy
  packed view. Support QKV, SwiGLU gate/up and expert-bank layouts, fullgraph compilation,
  checkpoint loading, meta materialization and device/dtype conversion.

- Add autotunable `gradient_quantization="recompute_both"` for recomputed
  MXFP8 MLPs: emit independent dX/dW FP8 derivatives on-chip, eliminating the
  BF16 derivative allocation and global round trip. Preserve numerical
  policies, partial-gradient fallbacks and automatic scratch ownership.
  Add calibrated graph warmup and invalidate MLP tuning with revision 44.

- Add opt-in balanced K-tile partitioning and 64/128-way FP32 workspace
  reduction for decomposed MXFP8 backward. Expand shared linear/MLP search
  with hardware-aware compound dW schedules, preserve numerical operand
  policies and legacy uniform semantics, and invalidate affected tuning
  namespaces (backward search 30/frontend 6, MLP search 42).

- Consolidate opt-in MS-EDEN backward research, caller-first dW scheduling,
  model-context UCB refinement, guarded preparation prototypes and matched
  SiTU decoder tools/tests. Preserve MXFP8 backward as the stable NVFP4 default;
  retain negative experiments and completed training evidence separately.

- Add experimental `NVFP4MLP` / `nvfp4_mlp`: fused FP32 SiTU gate/up,
  packed MXFP8 hidden storage, native NVFP4 forward projections and fully
  recomputed MXFP8 backward. Include explicit BF16 hidden policy, first-hit
  effort budgets, durable UCB tuning, immutable plans and bounded owned scratch.
- Remove the dynamic MXFP8 half-128-row dispatch cliff: consider existing
  native MMA64/MMA128 and masked row-major materialized seeds before falling
  back to fused execution. Preserve explicit configs, native legality and
  quantization numerics; no padded BF16 operands are introduced. Add native
  dX to backward opening coverage and invalidate affected search/frontend
  identities (forward frontend 9, preparation 4, backward search 29).
- Make scratch ownership automatic with ordinary default-mode `torch.compile`:
  retain compiled working sets beyond the runner LRU, share compatible ordered
  split workspaces, exclude cold tuning trials, and retire duplicate graph
  preparation contexts. Resource scopes and stream controls remain optional.
- Bind accessed RTX scratch to public PyTorch CUDA graph lifetime, including
  Inductor Graph Trees. Add `ExecutionResources`, selective preparation-stream
  retirement, per-stream private-pool ownership, and unique nested-cache/graph
  storage accounting. Unused stream pools no longer retain allocator reserve.
- Add optional execution-scoped FP32 split-workspace arenas with isolated
  overlapping lanes. Preserve existing quantized-operand alias legality and
  keep preparation/consumption liveness explicit.
- Fix backward search undercoverage with complete execution-family opening
  trials, shape-derived split chunks, inactive-coordinate deduplication and
  structural CTA coverage evidence. Extend linear/MLP search and preserve
  fresh-process cache lookup for the derived domain (backward revision 28).
- Support ragged token reductions in separate, row-major transpose quantizers
  using zero-filled final quantized blocks, without padded BF16 copies.
- Integrate fused `MXFP8GLU` and fully recomputed `MXFP8MLP`, their functional
  APIs, packed intermediate path, deployment plans, and shared first-hit tuning.
- Transfer outer-K-loop unrolling to packed MXFP8 linear, GLU, MLP and backward
  GEMMs. Expose independent factors 1/2/3/4/6/8/12 and preserve factor-one
  defaults and numerical policies. Fix NVFP4 regional fragment-factor reuse for
  smaller atom-M layouts; retain FP32 outer scaling.
- Add optional NVFP4 accuracy selection, offline PTQ calibration, native
  Four-Over-Six quantization and preparation studies. Experimental MS-EDEN
  backward remains opt-in; ordinary NVFP4 training retains MXFP8 backward.
- Calibrate short MXFP8 timing batches and distinguish correct execution from
  eligible latency evidence. Runtime MXFP8/NVFP4 may use a numerically checked
  seed when clocks are unstable, without installing an unmeasured winner.
  Invalidate older MXFP8 prequant/bwd measurements with revisions 11/26.
- Run complete pytest discovery in CI, add compiled BF16-optimizer lifecycle
  coverage, and exclude ignored private handoff notes from source packages.
  See `docs/mxfp8_glu_merge_qualification.md` for current evidence and the
  pre-existing DINO quality limits; this is not a 1.0 release certification.

- Fix NVFP4 shuffle and leader-broadcast participation masks for incomplete
  warps. Invalidate NVFP4 runtime winners (dynamic r8, delayed r3, regional
  r10, packed inference r5). Historical model heads require retraining.
- Reject incorrect TMA physical strides, oversized packed SMEM swizzles,
  impossible register-decrease requests and transposed quantizer partitions
  before compilation. Preserve arbitrary logical dimensions with safe loads.
- Quarantine experimental specialized regional epilogues (GPU hangs) and
  64-row NVFP4 GEMMs (large-grid numerical failures). Retained 128/256-row
  NVFP4 schedules mask logical tails; MXFP8 64-row CTAs are unaffected.
- Reject failed winner confirmations and nonfinite numerical comparisons.
- Fix first-hit fused MXFP8 tuning over compound coordinates without config
  properties. Revalidate legacy fused, prequantized, and backward cached
  trials/winners against current legality before reuse.
- Expand production qualification to default JIT-region and delayed inference,
  record source/runtime identities, and add serial dual-stack GPU release CI.

- Add evidence-oriented cross-SKU autotuning analysis: paired mutation effects,
  complete-shape-held-out pair ranking and fixed-budget replay, schedule
  archetypes, typed failure enrichment, raw-timing convergence, and
  proposal-time efficiency. Exact-SKU pretrained heads now use the same
  complete-shape holdout and stale trainer-revision artifacts fail closed.
- Fix NVFP4 packed storage at ragged K tails. A valid standalone encoding with
  an odd 1x16 block count has an eight-byte-unaligned packed row stride, while
  the native SM120 load path assumes 16-byte row alignment. RTX storage now
  pads to 32 logical values while preserving logical K. Add a CUDA regression
  and invalidate affected NVFP4 runtime winners.
- Advance JIT row-region NVFP4 to kernel revision 8. Add an autotunable
  register-hoisted SM120 epilogue for the proven 128x128, atom-N=2 fragment:
  each thread loads its two X factors once and one W factor per four
  accumulators, forms each FP32 product once, and reuses it before the sole
  BF16 conversion. It is bitwise identical to direct scaling and improves the
  measured 5070 Ti GEMM by roughly 1--7 us. Seed 5x4, 8x4, and 8x8 geometry
  basins while retaining geometry as a user-controlled numerical policy.
- Advance JIT row-region NVFP4 to kernel revision 7. Make the measured
  TMA/direct-MMA schedule the portable seed and add an autotunable
  `cta_cached` producer that retains each thread's BF16 quantization fragment
  across the exact current-amax reduction. It is bitwise identical to the
  conventional two-read producer, brings producer time to block-only parity,
  and invalidates revision-6 runtime winners. Keep regional factors and
  accumulator rescaling in FP32; discard slower packet/tile-factor caches and
  split-rescale experiments.
- Advance JIT row-region NVFP4 to kernel revision 5. Add a true
  producer/MMA/epilogue-warp pipeline: MMA warps publish FP32 accumulator
  tiles through SMEM, 1/2/4/8 dedicated epilogue warps apply regional scales
  and store BF16, and persistent tile i+1 MMA overlaps tile i epilogue. Expose
  epilogue warp/register/persistence coordinates to autotuning and select the
  measured eight-warp/eight-tile schedule only for saturated K<=1024 outputs.
  Add a focused epilogue schedule benchmark and bitwise equivalence test.
- Add an autotunable
  coalesced separate-rescale implementation, expose its values/warps/waves
  schedule, and replace the large-output portable seed with the measured
  fused direct-store, two-tile raster schedule. Old runtime winners are
  revision-invalidated rather than silently reused.
- Fix the retained NVFP4 module's stale `fixed_scale_pack` argument after
  fused-backend removal, and align production/benchmark validation with the
  stateful delayed-module and functional scaling contracts.
- Retire the experimental NVFP4 fused, CTA-region, delayed-region, and
  `regional` compatibility paths. The stable NVFP4 backend vocabulary is now
  `auto`/`materialized`; scaling policies are `jit_row_region`, `delayed`,
  `current`, and `block`.
- Replace the fused-schedule-shaped `NVFP4FwdConfig` with the focused
  `NVFP4ScaleConfig`. Kernel schedules remain in `NVFP4DynamicConfig`, while
  the scale config owns only exact/power-of-two and delayed-history policy.
- Version retained-family autotuning campaigns as v2 rather than mutating
  dataset-bearing v1 identities.
- Validate both supported PyTorch lines in CI. PyTorch 2.12 compatibility now
  handles the absence of `torch.Tag.out`, Python 3.12 slotted-dataclass super
  behavior, and CUDA-local TorchAO version identifiers such as
  `0.18.0+cu132`.

- Add an optional local DINOv3 ViT-S/16 regression matrix spanning BF16,
  TorchAO rowwise FP8,
  MXFP8/NVFP4 training and PTQ, layerwise numerics, fullgraph compilation, and
  compiled backward.
- Add a reproducible DINOv3 W4A16/W4A8 format study that distinguishes
  conceptual NVFP4 mixed-activation modes from the hardware-native SM120
  MXF4/MXFP8 instruction and attributes the remaining error to four-bit
  weights.

- Add TorchAO-style top-level MXFP8 and NVFP4 dynamic-training conversion plus
  MXFP8/NVFP4 packed-weight PTQ policies. Preserve original Parameters and
  optimizer references for training, make PTQ mutation atomic, retain shared
  module aliases, reject selected biases, and validate selective conversion in
  a compiled small torchvision Vision Transformer.

- Version installed runtime winners by kernel revision with cache schema v2;
  schema-v1 winners remain inspectable but are deliberately invalidated.
- Make packed NVFP4 block-only conversion use a unit FP32 tensor scale, and
  validate the complete native dependency contract before loading CuTe.
- Make current JIT row-region scaling the dynamic NVFP4 default with an
  asymmetric portable X=5/W=4 seed and fully independent autotuning axes.
  Explicit user geometry now overrides installed-winner geometry.
- Fix `NVFP4Linear.to_quantized_weight()` so JIT/delayed dynamic modules
  produce usable current-scaled packed modules while block-only conversion
  preserves block scaling.
- Add side-effect-free `MXFP8Linear.explain()` and `NVFP4Linear.explain()`,
  stable shared policy types, the `autotune="online"` spelling, and canonical
  MXFP8 `forward_config`/`dynamic_config` aliases.
- Narrow star-imports to the stable runtime surface while preserving direct
  legacy tuner imports, and add `rtx-autotune list-winners`.
- Add complete MXFP8/NVFP4 constructor, packed inference, runtime/checkpoint,
  distributed-boundary, and troubleshooting documentation.
- Replace delayed NVFP4's repeated CTA-local BF16 quantization with one
  persistent dual observer/quantizer followed by the native materialized GEMM.
  Amax observation shares the quantizer's operand reads, history rotation and
  power-of-two scale publication stay on device, and the compiled frontend has
  no eager reduction or scale-preparation operators.
- Add the independently versioned `nvfp4_delayed_fwd` autotuning, dataset,
  verification, promotion, and runtime-winner family.

## 0.18.0

- Rename the installable distribution to `rtx-blackwell` while preserving the
  public `import rtx` namespace and the `rtx.MXFP8Linear` / `rtx.NVFP4Linear`
  API.
- Freeze the native runtime support matrix at PyTorch 2.12.1 or 2.13.0 with
  CUDA 13.2, TorchAO 0.18.0, CUTLASS DSL 4.7.0 with the `cu13` extra, and
  Apache TVM FFI 0.1.13.post2. Validate this contract lazily before the first
  native kernel load so CPU-only imports remain safe.
- Split decoder training evidence into four independently checkpointed modes:
  BF16, MXFP8, NVFP4 delayed scaling, and NVFP4 block-only scaling. Record the
  exact linear/scaling and model/optimizer dtype policy in every manifest and
  report both steady runtime and final train/validation convergence.
- Replace the inherited batch-3 kernel-gate geometry with a measured physical
  batch of 24. Preserve the exact 460.8M-token budget and 4.608M-token warmup
  by reducing the schedule to 37,500/375 steps; record peak GPU allocation and
  token-denominated schedule fields in the artifact.
- Define the production precision contract explicitly: BF16 is the model and
  convergence baseline, sensitive reductions remain FP32, and production
  comparisons use FP32 optimizer state/master weights as an independently
  labelled policy axis.

## 0.17.0

- Support every positive logical M/N/K shape in the MXFP8 and NVFP4
  frontends. Fused kernels predicate scalar/vector BF16 tail loads and rely on
  on-chip zero fill; backward automatically selects the fused family when a
  decomposed native-layout reduction is illegal.
- Materialize only the unavoidable format storage tail: 32 logical values for
  MXFP8 and 16 for NVFP4. Standalone, dual, dynamic-X/AOT-weight, and fully
  packed quantization share the same physical contract, including naturally
  aligned vector loads and predicated final scale tasks.
- Preserve the original logical shape on TorchAO `MXTensor` and `NVFP4Tensor`
  operands while carrying the minimal physical K through GEMM. Advance the
  packed operand schema to version 2 and record logical/physical K in packed
  module metadata.
- Extend prospective autotuning manifests to ragged K and expose physical K,
  tail size, storage overhead, and scale bytes to portable cost models.
- Add a resumable full-decoder TinyStories convergence harness with identical
  initialization and step-indexed byte-token batches across BF16, MXFP8, and
  NVFP4, append-only metrics, and atomic model/optimizer checkpoints.

## 0.16.0

- Give NVFP4 dynamic, AOT-weight, and fully packed inference the same explicit
  configuration, installed-winner, runtime coordinate-tuning, policy, and
  cache-root controls as MXFP8. Export the public NVFP4 dynamic configuration
  and state tuner.
- Freeze public backend terminology at `auto`, `fused`, and `materialized` for
  both frontends. Preserve MXFP8 `prequant` as a normalized compatibility alias
  and keep existing dataset family identifiers unchanged.
- Add the unified MXFP8/NVFP4 production matrix covering eager/fullgraph
  compilation, training, dX-only/dW-only autograd, all inference packing
  states, delayed-scale stream/reset behavior, bounded caches, numerical
  checks, and long-FP32 dW reductions.
- Move delayed NVFP4 telemetry-size winner resolution behind a compiler
  constant boundary, preventing filesystem/device fingerprint work from
  entering fullgraph capture.
- Correct the shared persistent GEMM's final TMA drain phase to use the
  resolved per-CTA work count rather than the configured upper cap. This
  removes a pathological NVVM compile and invalid barrier phase when balanced
  persistence expands the launch grid, and advances every affected
  materialized-GEMM kernel revision.

## 0.15.0

- Add independently autotunable interleaved/preload MMA issue order, packed
  consumer scale stores, and barrier-free staged scale recycling to the shared
  materialized GEMM. Reject invalid `setmaxnreg` values before reaching NVVM.
- Promote tensor-core-native NVFP4 E4M3 scale emission into a three-stage TMA
  operand/scale pipeline. Preserve the consumer-staged row-major path as a
  fallback and expose both implementations through ordinary search axes.
- Seed one-wave and three-wave native-scale persistence regimes so bounded
  search covers both balanced small grids and throughput-oriented asymmetric
  grids early. Advance the dynamic NVFP4 kernel revision to 4.
- Verify hot and rotated `N=K=1536` speedups above 1.3x over the materialized
  MXFP8 baseline at M=128, 512, 1536, and 8192 on RTX 5070 Ti. Confirm the
  rotated `(1536, 6144, 1536)` three-wave schedule at 85.07 us versus 130.15
  us (1.530x) with exact agreement to the NVFP4 reference.

## 0.14.0

- Add balanced SM-count persistent grids to the shared materialized GEMM,
  decoupling the CTA launch count from the maximum output tiles per CTA and
  using grid-strided work assignment. Preserve exact fixed-grid partial-CTA
  coverage and expose the derived grid/work-slot quantities to cost models.
- Expand revision-3 dynamic NVFP4 tuning with native K=64/128/256 geometry,
  tensor-core-native scale emission and TMA scale transport, two-stream
  quantization, reciprocal/scale-computation variants, and component timing.
  Reject unsupported K=64 swizzles before compilation.
- Seed tuning with a fully mutable compound materialized implementation
  anchor. A bounded RTX 5070 Ti study recovered the 36-us M=N=K=1536 basin on
  its third trial and verified per-shape NVFP4 wins over the compiled MXFP8
  frontend at M=128, 512, 1536, and 8192 for N=K=1536.
- Add reproducible bounded manifests, public frontend backend selection in the
  comparison benchmark, and GPU regressions for balanced persistence and
  native physical scale transport.

## 0.13.1

- Lower dynamic fused, training, AOT-weight, and fully packed MXFP8 paths
  directly through Inductor external kernels. Compiled execution now retains
  the measured CuTe launch latency instead of paying opaque custom-op wrapper
  overhead, while AOTAutograd still captures the registered MXFP8 backward.
- Add opt-in row-region JIT outer scaling for dynamic NVFP4 X and W. The
  compiler-visible reductions emit adjacent scale/inverse/multiplier packs;
  rasterized and persistent CTAs select their packs from logical operand tile
  coordinates before fused quantization and MMA.
- Expose `scale_region_rows` on `nvfp4_linear` and `NVFP4Linear` with a
  one-row default for the regional policy; preserve tensorwise current,
  delayed-history, and block-only policies as independent comparisons, and
  advance the NVFP4 fused-kernel revision.

## 0.12.1

- Make current/JIT NVFP4 tensor-scale reductions compiler-visible. Inductor
  now fuses each amax, zero/tiny guard, power-of-two scale calculation, and
  reciprocal pack before calling the fused CuTe forward directly.
- Add direct Inductor launch paths for current-scale training/inference,
  dynamic-X/prequantized-W inference, and fully prequantized inference. Packed
  modules feed persistent raw TorchAO buffers directly without reconstructing
  tensor wrappers or performing runtime-winner filesystem work in the graph;
  fused schedule resolution is cached per device/shape/config rather than
  repeated on every launch.
- Add tagged allocation-free MXFP8 dX/dW out variants and expose gradient
  copies and result allocations to AOTAutograd/Inductor's memory planner.
  Atomic FP32 reduction workspaces now use stream-ordered CUDA memset rather
  than an opaque eager `zero_` kernel.
- Move every backward logical transpose from PyTorch `.T` dispatch into the
  CuTe JIT entry layout. G, W, and X reach the kernels in their original
  contiguous storage, with neither a GMEM/SMEM transpose nor a Torch metadata
  operation inside the registered backward launch.
- Verify `torch.compile(fullgraph=True, dynamic=False)` for current and delayed
  NVFP4 training, dynamic-X/prequantized-W inference, and fully prequantized
  inference on SM120.

## 0.12.0

- Add independent, composable autotuning families for NVFP4 dynamic-X/AOT-W
  and fully prequantized inference, including state-aware traffic/resource
  features, calibrated harnesses, promotion, runtime winner lookup, and a
  balanced portable campaign manifest.
- Support native 64-row NVFP4 GEMM tiles, K=64, and predicated ragged fused
  shapes. Generalize shared resource models to use the true four-bit operand
  width and 16-value NVFP4 scale vectors.
- Add selectable exact or power-of-two tensorwise scaling while retaining
  delayed power-of-two scaling as the training default. Validate delayed
  convergence, one-generation recovery, zero/tiny inputs, and current-scale
  TorchAO packing equivalence.
- Harden delayed scale state with non-aliasing double buffers, stream-aware
  rebootstrap, train/load-state resets, and a direct Inductor lowering for the
  stateful forward launch. Resolve the same installed MXFP8 backward winner
  for both public linear frontends and verify bit-identical gradients.
- Add paired eager/compiled end-to-end training and controlled convergence
  tools. Make their timing safe for the backward runner's private CUDA
  streams and include explicit gradient checks and optional profiler output.

## 0.11.0

- Implement native SM120/SM121 NVFP4 forward execution for
  `rtx.NVFP4Linear`: fused BF16 quantization and E2M1 block-scaled MMA for
  training, standalone TorchAO-compatible packing, dynamic-X/prequantized-W
  inference, and fully prequantized inference. Training continues to use the
  MXFP8 backward kernels.
- Make delayed power-of-two tensorwise scaling the module training default.
  Each fused CTA consumes the previous generation's tiny per-CTA amax state,
  prepares scales cooperatively, and emits the next state in the same kernel;
  retain current/JIT scaling as an explicit policy and bootstrap or rebootstrap
  safely on the first call and after shape changes.
- Generalize the fused forward and prequantized GEMM machinery across MXFP8 and
  NVFP4 physical operand widths, scale-vector sizes, MMA atoms, and output
  scaling while preserving the established MXFP8 launcher contracts and
  metadata-only backward transpose layouts.
- Add NVFP4 forward autotuning, delayed-telemetry
  traffic/resource features, promotion and runtime-winner support, a balanced
  16-context campaign, and a paired release benchmark that requires at least
  1.5x the tuned MXFP8 training-forward speed on its default shapes.

## 0.10.0

- Add fused dynamic quantization/MMA MXFP8 backward by compiling the
  forward-class CuTe kernel over row-major or metadata-only logical-transpose
  tensor layouts. dX and dW expose the complete dynamic forward schedule
  independently without materializing E4M3 operands or E8M0 scales in global
  memory.
- Add executable split-K dW with FP32 partial workspaces and serial, tree, or
  persistent-tree FP32 epilogues, an FP32 atomic alternative, and dual-stream
  dX/dW execution.
- Stage logical-transpose TMA operands in CuTe MN-major shared-memory layouts,
  add a native `ldmatrix.m8n8.x4.trans.b16` 128-bit SMEM-to-register path with
  its measured lane/register-to-K mapping, and emit K-major MXFP8 MMA tiles.
  Validate all backward families on SM120 through the production matrix.
- Keep config interning opaque to Dynamo so eager and
  `torch.compile(fullgraph=True)` share the same registered forward/backward
  kernels.
- Preserve the decomposed quantize-plus-GEMM implementation as an explicitly
  selectable family and measured untuned runtime seed; fused families remain
  fully autotunable while cross-CTA quantization reuse is developed. Advance
  the backward kernel revision.
- Use the persistent dual-operand quantizer for each decomposed backward GEMM
  by default after paired races showed gains across representative shapes;
  retain independent quantizer launches as a separate search family.
- Implement launch-level interleaved decomposed backward execution and remove
  unimplemented graph, cluster-reduction, and legacy persistent-GEMM choices
  from the active backward search space instead of spending trials on rejects.
- Add compound 128x256/256x128 TMA reuse-tile basins that lower MXFP8 staging
  and consumer registers atomically, allowing the backward tuner to discover
  true intra-CTA operand reuse without crossing an illegal intermediate.
- Add a persistent four-operand backward quantizer that emits the dX and dW
  E4M3/E8M0 operand pairs in one launch despite their different reduction
  lengths. Make it the runtime seed together with concurrent dX/dW GEMMs after
  paired races improved representative SM120 shapes by roughly 4--14%; retain
  the former per-matmul dual quantizers as an independent search schedule.
- Encode SM120 SFA/SFB atom-layout, complete-quantizer-warpgroup, and wide-CTA
  register constraints before compilation, and benchmark wide-CTA reuse with
  paired confidence intervals and a dedicated register/stage sweep.
- Add executable CTA-cluster operand reuse for fused forward/backward. The
  cluster owner quantizes once and publishes packed native E4M3/E8M0 tiles to
  peer-local SMEM with DSMEM stores; keep it searchable after representative
  5070 Ti measurements showed the synchronization cost loses at M512.
- Extend clustered operand reuse to the oriented cp.async/ldmatrix transport:
  peer CTAs elide the shared BF16 load and quantization while the owner
  publishes only the current native E4M3/E8M0 K slice. Keep the family as an
  explicit autotuning coordinate rather than a default after 5070 Ti races
  showed cluster synchronization losing at both M512 and M8192.
- Specialize dX-only and dW-only autograd requests so each compiles and caches
  only its selected backward matmul and quantizer instead of constructing the
  full two-gradient runner. Cover eager and fullgraph partial-gradient paths in
  the production matrix.
- Add `rtx-autotune verify-winners` for independently confirming and racing the
  latest finalists left by a wall-time-limited campaign. Make verification
  journals idempotently resumable, deduplicate legacy confirmations before
  racing, and let post-hoc summaries supersede shallower anytime winners during
  runtime-cache promotion.
- Add a frozen revision-19 backward calibration manifest. A ten-minute 5070 Ti
  wave produced 264 valid observations across twelve hot/rotating contexts and
  confirmed shape-specific improvements of roughly 4--8% without changing the
  portable default.
- Add 8/16/32-bit quantized GMEM store schedules and a CuTe `CopyG2SOp`
  logical-transpose transport family. Promote the 128-row, four-value,
  32-bit-store register schedule for backward after paired races improved
  M512/M1536/M8192 and wide-N cases by about 6.2/10.6/1.5/2.3 percent while
  remaining neutral at M128. Keep asynchronous transport independently
  autotunable: it beats the old seed in one representative case but loses to
  the matched register schedule.
- Generalize logical-transpose staging to 32/64/128-K CTA tiles. The 128-K
  family retains four E8M0 codes per row in SMEM and emits them with one
  aligned 32-bit store directly into the tensor-core-native `mma128` layout.
  Keep all tile/transport/store combinations searchable; at M512 the 32-K
  promoted schedule remains faster than the wider alternatives.
- Add persistent multi-output scheduling to the materialized MXFP8 GEMM used
  by decomposed backward and both packed inference states. Expose one to eight
  output tiles per CTA with raster, same-A, same-B, and serpentine locality;
  reconstruct exact TMA pipeline phases across unrolled output work and cover
  partial final CTAs without duplicate stores. Wire the family into all
  relevant autotuners and portable cost-model features. Keep one tile per CTA
  as the default: 5070 Ti measurements were 13.83 us versus roughly 25/49 us
  for two/four tiles at a 48-tile shape, while the best 768-tile persistent
  cases remained statistically level to slightly slower than the baseline.
- Add FP32 workspace and FP32 atomic split-K directly to the prequantized GEMM
  so the quantize-once backward seed can parallelize long dW reductions without
  duplicating operand quantization. Compose both paths with quad quantization,
  dual-stream execution, and the existing serial/tree/persistent-tree reducer;
  move dW reduction near the front of autotuning and model its actual split
  grid, launch count, and FP32 workspace. On a 5070 Ti at M=8192,N=K=512,
  four-way workspace/atomic split-K won paired races by about 28.9%; excessive
  splits lost, and every tested N=K=1536 case also lost because its unsplit dW
  grid already filled the GPU. Keep full reduction as the portable default and
  let the shape/device-aware tuner select this conditional family.

## 0.9.0

- Add dispersion-gated adaptive timing: stable screens stop after 3 samples,
  confirmations after 5, and paired races after 7; noisy measurements retain
  the full 5/11/11 budgets and every stopping decision is recorded.
- Add `rtx-autotune audit`, crash-tail/interior-corruption and identity checks,
  and `rtx-autotune install-winners` for atomic promotion of verified,
  device/shape/layout-specific runtime winners.
- Add disjoint `evaluate-pretrained` evaluation, ZIP-native dataset ingestion,
  exact-shape prospective summaries, compile-waste metrics, probabilities of
  beating random, and bootstrap confidence intervals.
- Reserve CuTe's measured 1 KiB GEMM wrapper overhead in static SMEM legality,
  preventing the observed 102,400-byte launch from reaching compilation on a
  101,376-byte RTX limit.
- Add a production matrix covering eager and fullgraph training/inference,
  both packed inference states, M=8192 dW accuracy, multiple streams, variable
  shapes, and bounded runner-cache eviction.

## 0.8.1

- Make random search retry progressively larger candidate pools before
  declaring a finite conditional space exhausted.
- Add coordinate-local search to the learned bandit portfolio and guarantee
  configurable bootstrap pulls for local and learned arms before UCB takes
  over.
- Report prospective coverage bounds, category/regime breakdowns, and matched
  treatment deltas with deterministic bootstrap confidence intervals.

## 0.8.0

- Bound shape/stream-specific MXFP8 forward and backward runner caches with
  configurable LRUs, cache statistics, and a synchronized public
  `rtx.clear_runtime_caches()` release boundary.
- Add a durable local ask/tell deployment which restores observations, issues
  leaseable work, records every response through the ordinary tuning store,
  and resumes against total trial and wall-time budgets.
- Separate architecture, physical device, compiler, environment, calibration,
  and kernel-source identities in new machine snapshots while preserving the
  existing bundle-path `machine_id`.
- Load dataset-promoted fused-forward, prequant-forward, and backward winners
  through the runtime frontends, including opaque first-execution resolution
  under `torch.compile`.
- Reject GEMM candidates against the actual CuTe launch SMEM footprint and add
  an opt-in, append-only exact deterministic-failure ledger isolated by
  prospective treatment and replicate.
- Expand CPU CI to Python 3.11 through 3.13 and the complete test suite, add
  package metadata validation, and provide a manually triggered self-hosted
  SM120 GPU workflow.

## 0.7.0

- Add a backend-neutral conditional search-space schema with dependent
  parameters, normalization, named constraints, mutation, and sampling.
- Add portable staged kernel tasks spanning static, compile, correctness,
  benchmark, and application fidelities, including typed failure provenance.
- Add serializable, resumable asynchronous ask/tell sessions, worker leases,
  out-of-order completion, partial evaluation, and explicit promotion.
- Wrap existing kernel adapters as portable tasks without changing RTX kernel
  integrations, and move trial outcomes out of the legacy MXFP8 module.
- Add per-context residual journals with crash-tail recovery and experimental
  treatment/replicate isolation.
- Add prefix-balanced task rotation, explicit random/random-local/hybrid
  portfolios, 5070 3-hour/6-hour launch profiles, and fixed-budget prospective
  optimizer summaries.
- Contain sticky CUDA device faults at worker-process scope, preserving the
  responsible observation and automatically resuming with the remaining
  campaign deadline instead of logging poisoned-context fallout.
- Stabilize supervised-run compiler identity and libNVVM discovery by restoring
  the preferred CUDA 13.2 toolkit path when a remote shell omits `CUDA_HOME`.

## 0.6.0

- Add CPU-only cross-device pretraining with revision-scoped latency, ranking,
  feasibility, conditional-effect, leave-one-device-out, and exact-SKU
  context-held-out artifacts with content integrity checks.
- Allow pretrained proposal priors in GPU campaigns while retaining local
  adaptation, bandit exploration, validation, and device-specific winners.
- Narrow the supported hardware surface to SM120/SM121 RTX Blackwell; remove
  planned SM110/Jetson Thor profiling and support claims.
- Add a resumable, nonstationary contextual bandit over random, learned-global,
  and model-local search strategies with cost-aware rewards and capped
  cross-context priors.
- Add coverage-first contextual bandit allocation across dataset contexts with
  milestone fairness, durable decision journals, and CSV/Parquet export.
- Add CLI controls for composing both allocation levels and a dedicated
  cross-device hierarchical-bandit manifest.
- Preserve the v2 manifest and sequential/breadth-first behavior as compatible
  control policies.
- Separate reusable bandit policy math from execution and dataset campaign
  lifecycle, and document repository, manifest, and benchmark boundaries.

## 0.5.1

- Prefer official PyTorch CUDA 13.2 wheels in `requirements.txt` and add a
  CUDA 13.0 fallback requirements file.
- Require TorchAO 0.18.0 or newer and install CUTLASS DSL with its `cu13`
  runtime extra.
- Make PyArrow a core dependency and add Apache TVM FFI 0.1.13.post2 and
  Einops to both distribution metadata and requirements.

## 0.5.0

- Replace the project-local packed operand dataclasses with TorchAO's canonical
  `MXTensor` and `NVFP4Tensor` tensor subclasses.
- Accept TorchAO-produced row-major and blocked-scale MXFP8 operands directly,
  including zero-copy views into the CuTe kernel-native scale shapes.
- Preserve the `rtx.MXFP8Tensor` spelling as an alias and additionally export
  TorchAO's canonical `rtx.MXTensor` name.
- Keep packed module state dictionaries as raw qdata/scales and versioned RTX
  layout metadata, independent of tensor-subclass serialization internals.
- Remove the old project-local dataclass constructor signatures; callers which
  construct operands manually should use TorchAO factories and attributes.

## 0.4.0

- Add distinct AOT-weight and fully-packed MXFP8 tuning families.
- Remove inactive operand-quantizer coordinates from both inference spaces.
- Add calibrated hot/rotating inference harnesses which exclude AOT packing
  from authoritative timing.
- Persist promoted winners in a device, shape, state, regime, and physical
  layout-specific runtime cache.
- Add a bounded cross-device inference pilot manifest.

## 0.3.0

- Rename the distribution and public package identity to `rtx`.
- Add the public `rtx.MXFP8Linear` and `rtx.NVFP4Linear` frontends.
- Add versioned `MXFP8Tensor` and `NVFP4Tensor` packed-operand contracts.
- Support dynamic BF16/BF16, dynamic-X/prequantized-weight, and fully
  prequantized MXFP8 forward states.
- Keep NVFP4 execution explicitly unavailable until its RTX kernel exists,
  while registering its forward, fake, context, and MXFP8-backward boundary.
- Make frontend and autotuner imports architecture neutral; SM120 CuTe modules
  are selected lazily at kernel compilation.
- Preserve v1/v2 autotuning family names and resume identities.
