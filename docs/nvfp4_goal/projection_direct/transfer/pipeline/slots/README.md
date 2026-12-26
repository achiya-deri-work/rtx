# D512 O at 4K with disjoint TMA output buffers

[Held-out pairs and tails](paired.csv) · [Search ranks](screens.csv) · [Nsight Systems](nodes.csv) · [Previous compact packer](../compact/README.md)

**Keep the existing dispatch.** Both RTX 5090s reached 1.35× MXFP8 forward on the eight-call median when selection included backward traffic. The two-slot control also cleared this median on both boards in the same runs. The best single-call median was 1.286× for the new selections. Backward exceeded 1.20× in every paired group.

## Held-out compiled training projections

All timings include fresh packing of BF16 X and W on every call. Both NVFP4 paths use the six-warp 4/6 packer, BF16 saves, cooperative dX and 64×64 dW issued first. MXFP8 uses the dynamic training plan 1 from the [earlier qualification](../../trace/README.md). One or eight independent sets of parameters, activations and gradients occupy each compiled replay. The graph excludes the attention core, other layers and the optimizer. The depth-eight result averages eight actual projections.

The first selection used repeated buffers. The second selected forward latency separately for each depth in a compiled forward/backward loop. Ratios use separate direct pairs. The minimum and group count refer to forward versus MXFP8.

| Selection | GPU | Calls | F vs MX | Min F | ≥1.35× | B vs MX | F+B vs MX | F vs compact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Repeated | 0 | 1 | 1.237× | 1.205× | 0/4 | 1.411× | 1.361× | 0.985× |
| Repeated | 1 | 1 | 1.269× | 1.225× | 0/4 | 1.523× | 1.452× | 0.976× |
| Repeated | 0 | 8 | 1.340× | 1.334× | 1/4 | 1.673× | 1.590× | 0.986× |
| Repeated | 1 | 8 | 1.347× | 1.342× | 2/4 | 1.659× | 1.582× | 1.001× |
| Training | 0 | 1 | 1.269× | 1.248× | 0/4 | 1.403× | 1.369× | 1.012× |
| Training | 1 | 1 | 1.286× | 1.259× | 0/4 | 1.496× | 1.451× | 1.010× |
| Training | 0 | 8 | 1.357× | 1.354× | 4/4 | 1.678× | 1.599× | 1.003× |
| Training | 1 | 8 | 1.355× | 1.347× | 3/4 | 1.655× | 1.580× | 0.997× |

The training-selected single-call schedules beat compact forward in six of eight groups. Joint time differed by at most 0.11% in those two pairings. In their separate MXFP8 pairings, compact reached 1.283× and 1.285×. The repeated-buffer choice consistently lost single-call throughput against compact. No backward work moved into forward. No slower forward schedule was accepted on the strength of backward timing.

At eight calls the compact control cleared 13/16 groups across the two searches. The selected candidates cleared 10/16. The two changes of selection and capture order happened together. GPU 0 used the same eight-call candidate both times and its median still moved from 1.340× to 1.357×. Treat differences this small as inconclusive.

## What the tuner saw

The [small screen](../../../../../../benchmarks/probe_projection_slots.py) used eight calls on the same buffers in one forward graph. Each candidate received four warmups and 24 randomized samples of 16 replays. The [training screen](../../../../../../benchmarks/probe_projection_live_slots.py) used 52 schedules with separate fullgraph compiled captures at each depth. It interleaved forward-only and forward followed by backward, with four warmup and 16 retained rounds. Every sample averaged 12 replays. The selector used only the forward duration with backward present between invocations. This isolates a forward-only decision while preserving the surrounding work.

| GPU | Repeated winner vs compact, µs | Rank of that winner in training at depth 1 / 8 | Depth-eight compact F alone → with B, µs |
|---|---:|---:|---:|
| 0 | 5.904 vs 6.013 | 51 / 1 | 6.062 → 7.064 |
| 1 | 5.648 vs 5.840 | 16 / 8 | 5.809 → 6.863 |

Both cards picked stripe two with two K stages and four independent 64×64 stores in the repeated screen. For one live call, GPU 0 favored a single 128×128 TMA store with conventional synchronization. GPU 1 favored two 64×128 stores with first-use waits removed and three K stages. For eight live calls both picked four independent stores, with stripe two on GPU 0 and stripe one on GPU 1. Switching from forward-only replay to forward/backward changes the preceding kernel, cache state and graph boundary. The timing difference alone cannot distinguish them.

The small screen took 19.8 seconds per GPU including compilation and checks. The training screen took 24.3–24.5 seconds, including 19.9–20.0 seconds of setup, and peaked at 3.96 GiB of PyTorch allocations holding all experimental graphs. These are development measurements. For first-hit use, remeasure a diverse shortlist including the incumbent at the intended graph depth before installing a close winner. A single timing on one repeatedly reused address is weak evidence for a different workload.

## Store ownership and checks

Each of 128 CTAs computes one 128×128 output with eight math warps. Warp 8 issues TMA input copies. Two or three K128 input stages retain the existing producer and release protocol. The packing CTA has six warps, and the math CTA has 320 threads including the two reserved loader warps. One invocation has exactly four K tiles. No physical input permutation, saved-state change or scale-policy change is required.

| Mode | C storage | Before writes | After each write |
|---|---|---|---|
| Ring | Two reusable or one to four disjoint slots | Wait and synchronize before every tile | Fence and synchronize all math warps |
| First use | One slot per output tile | Each slot starts unused | Fence and synchronize all math warps |
| Independent | One slot per output tile | Each slot starts unused | Fence all producers, seven warps arrive and continue, warp 0 waits then issues the store |

The two new modes require one CTA turn and enough slots to cover the full output without reuse. The original MMA retile maps each lane to its BF16 subtile fragment. Independent slot j has its own named barrier 6+j for 256 math threads. The original store tail waits for all shared-memory reads and joins all math warps before exit. The benchmark overrides the pipeline only during compilation of these qualified schedules. The ordinary two-slot ring keeps its waits.

For the four 64×64 buffers, GPU 0 cubins used 161 registers per thread with zero stack and local bytes. The new independent variant emitted nonblocking arrivals. The static count of DEPBAR.LE instructions fell from five to one compared with four ordinary stores. The trace showed 70,672 dynamic shared bytes per CTA against 54,288 for compact. Incremental graph capture peak for the two depths was 80.02 MiB for either NVFP4 variant and 85.27 MiB for MXFP8.

Nsight Systems recorded 64 forward calls per arm and depth. At one call, the pack-to-GEMM span shrank by 32 and 95 ns with independent buffers. The median gap to the next replay grew by 32 and 96 ns. The traces measure forward-only replay with node instrumentation. A negative pack-to-GEMM gap represents the programmatic dependent launch overlapping GEMM setup. Use unprofiled pairs for qualification.

All 52 schedules matched packed values, scale bytes, factors and output on six draws and matched Y, dX, dW and RNG in both graph depths on seeds 846 and 847. Held-out comparisons checked seeds 811–814 with a final redraw after timing. The [tests](../../../../../../tests/test_projection_slots.py) cover two overlapping streams, slot eligibility, archive rejection and exact regeneration of the earlier compact tables. No public dispatch or precision default changed.

## Reproduction

Use the [HOME environment](../../../../masked_e128/protocol.md) with PyTorch 2.15.0+cu132, CuTe DSL 4.9.0, Nsight Systems 2025.6.3 and a fresh output directory. Use the same GPU for each screen and its comparison. Set i to 0 or 1 and run one worker per idle GPU. Preserve the traces outside the checkout.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
rev=()
other=(--reverse)
if (( i )); then rev=(--reverse); other=(); fi
mkdir -p "$out/slotscode$i"
CUTE_DSL_KEEP=ptx,cubin CUTE_DSL_DUMP_DIR="$out/slotscode$i" \
  python -P -m benchmarks.probe_projection_slots "$out/slots$i.json"
python -P -m benchmarks.compare_projection_slots "$out/slots$i.json" "$out/sltpair$i.json" "${rev[@]}"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
  -o "$out/slttrace$i" python -P -m benchmarks.trace_projection_slots \
  "$out/slots$i.json" "$out/slttrace$i.json" "${rev[@]}"
python -P -m benchmarks.trace_projection_slots "$out/slots$i.json" "$out/slttrace$i.json" --export
python -P -m benchmarks.probe_projection_live_slots "$out/sltlive$i.json" "${rev[@]}"
python -P -m benchmarks.compare_projection_live_slots "$out/sltlive$i.json" "$out/sltfinal$i.json" "${other[@]}"
```

The archive audit expects the measured launch geometry, including the four disjoint slots in the first search. A different winning geometry needs a corresponding trace check. After both boards finish, run `python -P -m benchmarks.report_projection_slots --root "$out"`.
