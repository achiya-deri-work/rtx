# Five full training stacks on RTX 5090

Measured 23 December 2026 on RTX main `f5f2fec` with the [panel driver](../../benchmarks/profile_model_panel.py). [Timing samples, plan IDs and per-phase breakdown](measurements.json) · [Nsight Compute counters](hardware.csv)

[Follow-up with CuTe projection gradients and expert backward measurements](projection_prep.md)

[Moving expert preparation into forward, with paired forward and backward timings](expert_dataflow.md)

## Update time

Each column averages the medians of two fresh processes with 40 updates apiece. Phase medians can sum to a slightly different number. Each stack ran on one GPU. Peak GiB measures PyTorch allocations from graph capture through warmup in the second process. Restarting peak tracking at replay misses temporary graph storage. Reserved GiB includes the allocator's pool.

| Stack | Total / active M | Tokens | Forward ms | Backward ms | AdamW ms | Update ms | Wall ms | k tokens/s | Peak / reserved GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense512 | 27.4 / 27.4 | 2,048 | 0.73 | 1.96 | 0.28 | 2.98 | 2.99 | 687.7 | 0.43 / 0.53 |
| Dense1024 | 135.6 / 135.6 | 8,192 | 6.07 | 25.64 | 1.27 | 32.98 | 32.98 | 248.4 | 2.24 / 2.76 |
| Packed MoE512 | 62.3 / 18.2 | 4,096 | 3.74 | 4.63 | 0.61 | 8.99 | 8.94 | 455.8 | 1.08 / 1.22 |
| MoE768 | 302.6 / 38.4 | 30,720 | 19.88 | 35.94 | 2.84 | 58.66 | 58.51 | 523.7 | 9.55 / 11.15 |
| MoE1B | 1,005.8 / 99.9 | 25,600 | 50.18 | 84.09 | 9.36 | 143.62 | 143.04 | 178.2 | 18.01 / 20.26 |

Active parameters count all shared weights plus top-4 routed weights per token. The optimizer updates every expert. Each workload has different work per token.

| Stack | Depth × width | Attention | Lengths | SwiGLU width or experts × width | Shared width |
|---|---|---|---|---|---|
| Dense512 | 8 × 512 | Bidirectional MHA, 8 × 64 | 4 × 512 | 1,536, saved MXFP8 | — |
| Dense1024 | 12 × 1,024 | Causal GQA, 8 Q / 2 KV × 128 | 4 × 2,048 | 2,816, fused residual and norm | — |
| Packed MoE512 | 8 × 512 | Bidirectional MHA, 8 × 64 | 256, 576, 1,024, 1,600, 256, 384 | 32 × 128 | 256 |
| MoE768 | 8 × 768 | Bidirectional MHA, 12 × 64 | 60 × 512 | 60 × 256 | — |
| MoE1B | 12 × 1,024 | Bidirectional MHA, 8 × 128 | 25 × 1,024 | 100 × 256 | 288 |

## Where the time went

Approximate ms per update from two full-depth CUDA graph traces per model. Attention includes QKV, QK normalization, RoPE, the attention core and output projection. The FFN column covers dense or routed experts with packing, activation and token reduction. Routing includes affinities, Sinkhorn, balancing, repair, metadata and gradients. Norm includes residual work. Ends include embeddings, classifier, final norm and loss.

| Stack | Attention | FFN | Shared | Routing | Norm | Ends | AdamW | Unassigned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense512 | 1.09 | 1.38 | — | — | 0.14 | 0.09 | 0.28 | 0.00 |
| Dense1024 | 11.62 | 17.33 | — | — | 2.19 | 0.35 | 1.27 | 0.23 |
| Packed MoE512 | 2.67 | 1.32 | 1.02 | 1.57 | 0.45 | 0.12 | 0.61 | 1.24 |
| MoE768 | 19.39 | 18.36 | — | 6.73 | 8.01 | 1.10 | 2.84 | 2.24 |
| MoE1B | 46.62 | 33.92 | 10.29 | 22.70 | 14.16 | 0.96 | 9.35 | 5.65 |

Repeated kernel sequences were grouped by their positions around attention, routing metadata, expert and normalization launches. Each phase's traced kernel times are capped proportionally at its uninstrumented median when their sum runs high. Positive gaps remain unassigned. Dense512 backward traced 2.56 ms against 1.97 ms ordinarily. Packed MoE forward traced 2.51 ms against 3.74 ms. Treat the small-model breakdown as approximate, especially around conditional routing. Optimizer time comes directly from events.

## Optimization priorities

1. **Output projection weight gradient across all five stacks.** The Triton `_project` backward decodes MXFP8 O in the reduction loop. It costs 0.20, 2.94, 0.54, 2.86 and 9.25 ms respectively, comparable to the core attention backward at 0.17, 3.21, 0.72, 2.85 and 9.30 ms. Tensor activity on the weight gradient ranges from 12.7% to 43.9%. Compare tiled or split-reduction CuTe schedules at the existing precision and include their workspace and final reduction.
2. **Wide expert-count routing.** The 1B column quantile costs 11.14 ms over 60 launches. The wide column selector currently excludes 100 experts at 25,600 rows. The selected 256-thread kernel needs 100 items per lane and exceeds the 64-item cache limit. Isolated counters show 656 MB of L2 traffic for a 10.24 MB matrix. The 60-expert byte selector sees 59 MB for 7.37 MB of input. Test the wider selector on the 100-expert shape, checking exact prices, assignments and repair. The isolated inputs were synthetic and warm in cache.
3. **Expert backward preparation.** Preparing gradients, moving activations and evaluating derivatives costs 6.46 ms on the 303M and 13.22 ms on the 1B, against 4.26 and 6.96 ms for the four backward GEMMs. Representative preparation and derivative kernels reach roughly 79–89% of sustained DRAM throughput. Prioritize reducing bytes transferred. The 303M norm and residual path also costs 8.01 ms. Compare the specialized warp-norm and prepacking paths separately.
4. **Dense SwiGLU backward.** On Dense1024 the MLP takes 14.15 ms backward versus 3.19 ms forward. Its recompute and derivative kernel alone costs 3.92 ms, with 29.6% tensor activity and 32.1% DRAM throughput. A saved-product or alternative derivative schedule is worth testing with an explicit memory budget.

## Measurement scope and checks

- Two local RTX 5090s, driver 595.112.07, Torch 2.15.0+cu132, CuTe DSL 4.9, Nsight Compute 2026.2.1. GPU 0 ran Dense512, packed MoE and MoE768. GPU 1 ran Dense1024 and MoE1B. Each model had a private winner directory. Balanced tuning allowed 128 MiB extra saved storage for dense choices.
- Synthetic byte IDs and targets on device, tied classifier, cross-entropy on all tokens. Each transformer block and the head use fullgraph Inductor, then outer graphs replay forward, backward and fused Torch AdamW with native parameter and state dtypes. Graphs overwrite gradients. The 16-step synchronized wall check includes device-to-device batch selection. Input I/O, compilation, validation and checkpointing are excluded. These runs measure throughput only.
- MXFP8 attention and QKV with row-scaled O and default projection backward. Public BalancedMoE uses NVFP4 forward with dynamic AMAX scaling and MXFP8 input and weight gradients. Shared experts use MXFP8. Packed attention honors sequence offsets. The router balances the flattened token pool. The specialized hybrid scaling, optimizer-time weight packing, per-sequence routing, warp RMSNorm and Muon from separate 303M training studies are outside this panel.
- The ninth distinct router hit Torch's default eight-specialization limit because the router carries an identity guard. The driver allows one specialization per layer in its own process. No production settings changed.
- Two process medians differed by at most 0.59%. Captured loss matched uncaptured compiled loss for the same batch and weights. The largest relative L2 difference over a concatenation of gradient norms and sampled gradient entries was 0.189%. All losses were finite, every parameter had a gradient, and the repeat showed zero live allocation growth over 40 timed updates. This checks replay consistency, without establishing BF16 parity or convergence.
- Direct Nsight Compute node replay of conditional routing hit the balance assertion on packed and 1B attempts. Discarded those captures. Timing and PyTorch traces use live routing. Sparse counters use a representative compiled block with pre-recorded balanced routes and differentiable route weights. The separate column probe checked all three ranks against Torch top-k. The counter file contains 301 actions. Ignore occupancy for quantitative comparisons because 60 raw replay readings exceeded 100%. Counter durations are diagnostic only.

## Reproduction

Use an idle SM120 GPU and a fresh private directory. Run from the repository root. Replace `moe1b` with another name from the panel driver as needed.

```bash
export CUDA_VISIBLE_DEVICES=1 CUTE_DSL_USE_EXTENSION_COMPILER=1
root=$(mktemp -d)
export TORCHINDUCTOR_CACHE_DIR="$root/ind" TRITON_CACHE_DIR="$root/triton"
export RTX_CUTE_OBJECT_CACHE_DIR="$root/cute"
mkdir -m700 "$RTX_CUTE_OBJECT_CACHE_DIR"
python -m benchmarks.profile_model_panel moe1b "$root"
python -m benchmarks.profile_model_panel moe1b "$root" --repeat
ncu --profile-from-start off --replay-mode kernel --graph-profiling node \
  --clock-control none --cache-control none \
  --metrics gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum \
  -o "$root/block" python -m benchmarks.profile_model_panel moe1b "$root" --counters
```

Local raw traces, plans, isolated counter probe, attribution scripts and profiler exports are under `autotune_logs/model-profile-1223-f5f2fec/`. Only use recorded routes from your own trusted run.
