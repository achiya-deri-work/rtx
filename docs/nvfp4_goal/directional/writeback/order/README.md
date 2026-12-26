# Why backward slowed with optimizer-owned weights

Both implementations already enter backward with the two transposed weight operands. The current directional path writes them during forward. The [delayed writer](../README.md) writes them at the previous AdamW update. Both still prepare the batch-dependent gradients and activation partners.

**A compiler scheduling change explains the observed regression.** Constraining gate/up dW to follow the dX token reduction restored backward parity and improved complete routed throughput by 5.71–5.74% against the equally scheduled current trainer. The [Inductor pass](../../../../../benchmarks/situ_backward_order.py) targets only this experimental standalone graph on Torch 2.15. It keeps peak memory scheduling enabled. It adds one ordering dependency and no tensor computation.

## Launch evidence

All four variants launch 20 backward kernels. The two gate/up GEMMs have identical shapes at 256 slots per expert. To distinguish them we logged the [captured call parameters](capture.json) separately. The dX kernel uses an expert-row outer factor and dW uses a pair of scalar factors. The [profiler table](launches.csv) gives zero-based indices and medians of 26 replays after four warm replays.

| Weight path | Down dW index | Last three launches | dX GPU 0 | dX GPU 1 |
|---|---:|---|---:|---:|
| Current | 16 | dX, reduce, gate/up dW | 34.38 µs | 34.88 µs |
| Delayed | 16 | gate/up dW, dX, reduce | 45.86 µs | 44.99 µs |
| Current with dependency | 9 | dX, reduce, gate/up dW | 26.18 µs | 25.49 µs |
| Delayed with dependency | 9 | dX, reduce, gate/up dW | 25.70 µs | 25.15 µs |

The dependency also moved down dW earlier. The results measure the resulting schedule as a whole. Individual kernel savings do not add directly to the uninstrumented phase savings. In the delayed path, AdamW fell by 31–33 µs when the gate/up weight gradient was produced last. That is consistent with improved locality between gradient production and consumption. Hardware cache counters were not collected.

[Equal-scale probes](residency.csv) removed the lag, checked exact outputs and gradients, and varied residency outside the backward timer. With a 256 MiB sweep after forward, prepacked backward still took 230.96 versus 225.44 µs on GPU 0 and 229.07 versus 220.34 µs on GPU 1. Reading both prepacked backward banks immediately before backward did not close the gap either. Switching off peak-memory reordering globally [hurt both paths on GPU 0](nop0.json). Keep the dependency local.

## Matched update

8,192 tokens, D768, E128, top four, H128. Both paths got the same dependency. The existing [comparison protocol](../protocol.md) charges weight preparation to its actual producer. Each group has four observations per arm of six CUDA Graph updates per observation. Each card reversed the other's build and trial order. Durations are pooled medians in µs. Speedups are medians of the four group ratios. [Group ratios and percentiles](timing.csv) · [GPU 0](orderpair0.json) · [GPU 1](orderpair1.json)

| Phase | GPU 0 current → delayed | Speedup | GPU 1 current → delayed | Speedup |
|---|---:|---:|---:|---:|
| Forward | 166.25 → 92.77 | 1.788× | 162.30 → 90.48 | 1.797× |
| Backward | 207.77 → 206.34 | 1.008× | 203.59 → 202.24 | 1.006× |
| Forward + backward | 374.34 → 299.17 | 1.251× | 365.81 → 292.77 | 1.251× |
| AdamW | 730.70 → 746.35 | 0.980× | 728.85 → 742.49 | 0.981× |
| Total | 1105.30 → 1045.27 | 1.057× | 1094.55 → 1035.09 | 1.057× |

On the delayed path alone, changing order gained 4.82–5.37% in backward and 3.94–4.07% per update. On the current path alone it gained 1.02–1.34% in backward and 0.07–0.36% per update. The scheduling change preserved exact outputs, gradients, RNG progression and optimizer state on changed inputs and dispatch. Same-policy pairs checked equality again after every group. The current and delayed scaling policies can produce different rounding. This test excludes routing decisions, shared experts, other layers and accumulation. Full-model speed and delayed-scale learning remain open.

## Reproduction

Use the [parent environment](../README.md) and run the following from the repository root. GPU 1 uses the reverse flag. Timing and capture inspection run separately.

```bash
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    reverse=()
    if [ "$i" = 1 ]; then reverse=(--reverse); fi
    python -m benchmarks.profile_situ_writeback "$out/trace$i.json" "${reverse[@]}"
    python -m benchmarks.profile_situ_writeback "$out/ordered$i.json" --ordered "${reverse[@]}"
    python -m benchmarks.compare_situ_backward_order "$out/orderpair$i.json" "${reverse[@]}"
done
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_situ_writeback "$out/nop0.json" --no-peak-order
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.check_situ_backward_order "$out/capture.json"
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_backward_order "$out"
```
