# NVFP4 sparse encoder profile

20 December 2026 · [Training study](sparse_precision.md) · [Measurements](sparse_moe_profile.json.gz)

The [follow-up measurements](sparse_speed.md) test the router and optimizer
changes and compare training with two expert moment formats.

**Initial finding.** Changing two existing settings took 6.2%
off a complete NVFP4 step with identical loss on 16 replays of different
batches. The larger 12.2% win also changes forward reduction order and
needs a learning comparison. Both changes target work shared with MXFP8.

## What the precision change buys

RTX 5090, Torch 2.15.0+cu132, CuTe DSL 4.9. Seed 841, update 12,000 of the
NVFP4 SwiGLU run. Both formats start from these weights. One pool of
7,680 tokens, 15 bidirectional sequences of length 512, eight D768 blocks,
60 experts, top four, 512 slots per expert, H256. 302.6M parameters,
38.4M active per token. Amax gate, BF16 intermediates in NVFP4, MXFP8
expert backward in both arms. The MXFP8 arm saves a packed gated product.
All times below are CUDA event medians. Speedups use the median of the
four within-group ratios.

| Scope | MXFP8 | NVFP4 | Speedup |
|---|---:|---:|---:|
| Frozen block 4 experts, no grad | 237.6 µs | 201.1 µs | 1.182× |
| Frozen block 4 experts, forward + backward | 716.3 µs | 681.8 µs | 1.050× |
| Complete step, original router | 33.674 ms | 33.380 ms | 1.009× |
| Complete step, wider router in both directions | 29.584 ms | 29.359 ms | 1.008× |

The two complete-step differences sit inside a 2% timing tolerance.
The expert comparison fixes the real input, assignments, weights and
upstream gradient from an eager pass through the trained encoder. The
no-grad measurement includes packing and combine. It excludes the router.
The complete model recalculates routes and gradients in each format.
The original study's 222.5 vs 224.1 kB/s over three seeds is consistent
with this small overall difference.

## Where a step goes

Nsight Systems, mean kernel time per NVFP4 replay across three replays.
The columns sum to serialized kernel time. The remaining roughly 0.77 ms
on the original step includes gaps and differences between captures.
Routing here counts named RTX kernels. Dense GEMMs include attention
projections, router projections and the output head. The RMSNorm bucket
includes fused work such as the first input maximum.

| Component | Original ms | Wider both ways ms | Original share of 33.38 ms |
|---|---:|---:|---:|
| Publish grads, norm, clip, AdamW and write model parameters | 10.174 | 10.174 | 30.5% |
| Sinkhorn column normalization | 4.581 | 0.495 | 13.7% |
| Remaining native routing, including quantiles and quota repair | 2.511 | 2.526 | 7.5% |
| Dense BF16 GEMMs | 4.986 | 5.005 | 14.9% |
| Flash attention core | 1.994 | 1.971 | 6.0% |
| RMSNorm and associated fusions | 2.124 | 2.120 | 6.4% |
| NVFP4 routed expert forward | 1.490 | 1.487 | 4.5% |
| MXFP8 routed expert backward | 3.670 | 3.668 | 11.0% |
| Other model kernels | 1.082 | 1.082 | 3.2% |

Only **0.321 ms** is the 16 forward FP4 GEMMs. Doubling their speed
in isolation saves about 0.16 ms, or 0.5% of the step. In contrast,
the column kernel reduction of 4.086 ms accounts for almost all of the
observed 4.073 ms step reduction. The step already uses CUDA graphs.

## Does expert precision change optimizer cost?

The three formats use the same 302.6M-parameter FP32 master update,
including both AdamW moments. The number of parameters touched by the
optimizer is independent of the 38.4M active per token. The 49 gradient
conversion kernels and 67 update kernels had identical symbols, grids and
block sizes across formats. Mean kernel time in milliseconds over three
graph replays on GPU 1 follows. BF16 was captured separately on the same
checkpoint. The small spread has no practical significance.

| Expert path | AdamW alone | Update including AdamW, norm, clipping and writeback | Update plus gradient publication |
|---|---:|---:|---:|
| BF16 | 5.571 | 9.005 | 10.177 |
| MXFP8 | 5.565 | 8.999 | 10.168 |
| NVFP4 | 5.570 | 9.004 | 10.174 |

The optimizer takes a larger fraction of the faster steps. Weight packing
and outer scale reductions are charged to the expert forward kernels.

## Routing experiment

The training recipe pins the router with autotuning off. Its flat column
kernel uses four tiles of 16 experts and eight shards. Each launch has
32 blocks on 170 SMs. With 64 shards and 256 threads, it launches 256
blocks, with shorter serial scans. FP32 history, solver iterations and
selection policy stay fixed. The configuration axes already exist in
[the router tuner](../rtx/autotune/routing.py). The following settings
are candidates for this shape. No library default changed.

| NVFP4 comparison | Original → candidate | Speedup | Median relative gradient L2 | Max absolute loss change |
|---|---:|---:|---:|---:|
| Unchanged replay | — | — | 0.425% | 0 |
| Backward only, GPU 0 | 33.982 → 31.887 ms | 1.066× | 0.512% | 0 |
| Both directions, GPU 1 | 33.408 → 29.335 ms | 1.138× | 8.914% | 0.002102 |

Use each row's own baseline. Gradients compare the concatenated full-model
gradients before clipping with one reference replay on each of the final
16 training batches, all using the same final weights on GPU 0. The
backward-only maximum was 0.610%, compared with 0.542% for a repeat.
Both directions ranged from 7.46% to 10.83%. Loss differences had both
signs. This measures sensitivity, with no evidence yet about convergence
under the altered router.

The single-layer screen gave identical assignments and inverse indices on
block 4 with the wider configuration. Maximum route weight difference was
2.09e-7 and the worst relative gradient L2 across router inputs and
parameters was 0.0243% with a fixed random upstream gradient. The much
larger full-model difference warrants checking propagation through hard
selection and activation quantization. This probe cannot identify which
boundary amplified the perturbation.

To try the conservative option at construction, use the original study
configuration as `base` and pass this config to `BalancedRouter`.

```python
from dataclasses import replace

candidate = replace(
    base,
    backward=replace(base.backward, threads=256),
    flat_column_shards_backward=64,
)
```

### Would an FMA approximation help Sinkhorn?

Keep the hardware exponential on this workload. Disassembly shows
`MUFU.EX2` in all three forward stages. The table gives medians across the
five iterations of block 4. XU measures the full special-function instruction
pipe as a fraction of sustained peak over elapsed cycles. Stall percentages
are per active warp. These counters have different denominators.

| Kernel | XU original → wider | Long scoreboard original → wider | Math pipe throttle, wider |
|---|---:|---:|---:|
| Row | 4.07 → 4.10% | 33.4 → 31.8% | 0.35% |
| Column partials | 0.10 → 1.26% | 86.2 → 62.7% | 0.48% |
| Column apply | 0.14 → 1.66% | 82.2 → 68.6% | 0.30% |

This points to dependent loads with too few concurrent warps. Even
restricted to active cycles, mean XU utilization stayed below 4% in the
wider column kernels and 12% in rows. Backward uses saved FP32 history
and has no exponential in these reductions. Replacing forward exponentials
with a polynomial would introduce another rounding change. No polynomial
variant was timed. First try preloading independent rows into registers
and retaining their values across the maximum and sum passes. Preserve
the reduction order and measure register pressure and spill traffic.

## Expert bottlenecks and next experiments

1. **Produce fresh outer weight scales during the optimizer writeback.**
   The gate/up and down weight maxima take 0.236 + 0.159 ms per step.
   That is 26.5% of the forward expert region. The two separate passes
   read about 566 MB of BF16 weights across eight layers. On immutable
   block 4 weights, supplying those two exact values early cut expert
   training from 683.0 to 631.3 µs and no-grad from 202.4 to 155.8 µs.
   The second card reproduced 681.5 → 630.7 and 199.3 → 152.7 µs.
   Outputs, dX, both dWs and route weight gradients matched bitwise.
   Training must compute maxima over the **newly rounded BF16** weights
   each update. Try a partial amax in the existing FP32 → BF16 store
   followed by a small final reduction. The gross saving is around 1.2%
   of a step before charging that work. For static inference weights,
   cache packed weights and scales together and invalidate on mutation.
2. **Reduce repeated reads in expert backward.** Of 3.670 ms, only
   1.210 ms goes to the four MXFP8 GEMMs per layer. Preparing dY and X
   takes 0.688 ms, computing route gradients 0.614, packing transposed
   weights 0.516, derivative packing 0.379 and reducing dX 0.264.
   First test computing partial route dot products while dY is resident
   in [Prepare](../rtx/kernels/mxfp8_moe_saved.py). Use the original
   unweighted FP32 gradient and actual BF16 forward output. Charge the
   extra output read, partial reduction, registers and occupancy. A fused
   pass can save only the redundant reads and launch costs.
3. **Reduce optimizer traffic for overall throughput.** AdamW itself is
   5.570 ms. Gradient publication, norm, clipping and weight copy take
   1.169, 0.750, 1.581 and 1.095 ms. The model is sparse per token but
   updates every expert. Test accumulating FP32 norm partials during
   publication and applying the clip coefficient in the optimizer.
   Preserve FP32 masters, moments, decay and clipping semantics. This
   opportunity is shared across formats.
4. **Revisit hard routing and the dense block.** Quantile selection alone
   costs 1.095 ms even with wider Sinkhorn. Profile a sharded column
   quantile with matched tie behavior. The study uses ordinary dense
   projections and PyTorch SDPA. A separate identical-router comparison
   can test the RTX attention stack. Keep GEMM tile sweeps lower priority.

Nsight Compute recorded high DRAM throughput for backward transposed
weight packing (89%), dY/X preparation (84%), route gradients (79%),
derivative packing (90%) and dX reduction (89%). The FP4 gate and down
GEMMs reached 69% and 36% tensor-pipe activity during active SM cycles,
with 72% and 79% DRAM throughput. These are different denominators.
They do not measure achieved peak FLOP/s. Both GEMMs use 168 registers
per thread, 91,168 dynamic shared bytes per block and about 18% achieved
occupancy. Use these as diagnostics from kernel replay with warm caches.
The report uses unprofiled events for speed and graph traces for attribution.


## Reproduction

Use the [training environment and corpus](sparse_precision.md), an idle
SM120 GPU and a fresh private directory. Set `CKPT` to seed 841's
`swiglu/latest.pt` and `P` to that directory. The generated fixture contains
actual weights and training tensors. Use a new fixture for every checkpoint.

```bash
export CUDA_VISIBLE_DEVICES=0 CUTE_DSL_USE_EXTENSION_COMPILER=1
umask 077
mkdir -p "$P"
args=(--checkpoint "$CKPT" --fixture "$P/block4.pt")
profile=(python -m benchmarks.profile_sparse_moe)
"${profile[@]}" expert time "${args[@]}" --output "$P/profexp.json"
"${profile[@]}" full time "${args[@]}" --output "$P/proffull.json"
"${profile[@]}" full check "${args[@]}" --output "$P/checkroute.json"
python -m benchmarks.profile_sparse_router "${args[@]}" --output "$P/sweepflat.json"
for run in scaleoracle verifyoracle; do
  "${profile[@]}" expert time "${args[@]}" --formats nvfp4 nvfp4_scales --output "$P/$run.json"
done
"${profile[@]}" full time "${args[@]}" --formats nvfp4 nvfp4_adjoint --output "$P/backroute.json"
"${profile[@]}" full time "${args[@]}" --formats nvfp4 nvfp4_wide --output "$P/wideroute.json"
"${profile[@]}" full time "${args[@]}" --formats mxfp8_wide nvfp4_wide --output "$P/widepair.json"

trace=(nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi
       --capture-range-end=stop --sample=none --cpuctxsw=none --export=sqlite)
"${trace[@]}" -o "$P/traceexp" "${profile[@]}" expert trace "${args[@]}"
"${trace[@]}" -o "$P/tracefull" "${profile[@]}" full trace "${args[@]}"
"${trace[@]}" -o "$P/tracewide" "${profile[@]}" full trace "${args[@]}" --formats nvfp4_wide
"${trace[@]}" -o "$P/tracebfupdate" "${profile[@]}" full trace "${args[@]}" --formats bf16

compute=(ncu --profile-from-start off --replay-mode kernel --cache-control none --clock-control none)
metrics=gpu__time_duration.sum,lts__t_bytes.sum,sm__warps_active.avg.pct_of_peak_sustained_active
metrics+=,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed
metrics+=,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
for fmt in mxfp8 nvfp4; do
  report="$P/${fmt}expert"
  "${compute[@]}" --metrics "$metrics" --export "$report" "${profile[@]}" expert counters "${args[@]}" --formats "$fmt"
  ncu -i "$report.ncu-rep" --csv --page raw --print-units base > "$report.csv"
done
router_metrics=sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_elapsed,sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active
router_metrics+=,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed
router_metrics+=,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
router_metrics+=,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct
"${compute[@]}" --kernel-name 'regex:.*Flat(Columns|Rows).*' --metrics "$router_metrics" --export "$P/router" python -m benchmarks.profile_sparse_router --counters "${args[@]}"
ncu -i "$P/router.ncu-rep" --csv --page raw --print-units base > "$P/router.csv"
ncu -i "$P/router.ncu-rep" --page source --print-source sass > "$P/router.sass"
python -m benchmarks.sparse_moe_timeline "$P" "$P/results.json.gz"
```

The commands above can run sequentially on one card. The recorded expert
timings, counters, gradient checks and backward-only timing used GPU 0.
The other step timings, router screen and second scale check used GPU 1.
Both were RTX 5090s. Each pair used one device, warmed compiled graphs,
five warmup samples per arm and 16 measured observations per arm. Each
observation averages two whole steps or 12 expert replays. The order was
ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups.
One MXFP8 expert training observation set triggered a variation flag.
All four group ratios favored NVFP4 by 4.6–4.9% in latency.

The complete step uses the study's captured model, loss, backward,
gradient publication and optimizer graphs. It uses freshly initialized
AdamW state and zero learning rate to keep weights fixed. Data transfers,
logging, compilation and validation are excluded. The screen uses seven
samples of eight router replays per candidate. Nsight Systems 2025.6.3
and Nsight Compute 2026.2.1 supplied separate traces and counters.
The analyzer matches the observed kernel sequence for these versions.
Recheck boundaries after changing Inductor or the expert implementation.
