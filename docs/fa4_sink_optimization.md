# Faster zero-value sink training on SM120

On the RTX 5070 Laptop GPU, the optimized exact sink path delivered **1.48–1.62×** the training throughput of the previous corrected build over eight matched batch-16 comparisons. All four gradients for a supplied logit remain enabled. The ordinary FA4 dispatch and public API retain their existing behavior. [Timing blocks, symbols, oracle errors and environment](fa4_sink_optimization_5070.json)

## Paired training measurements

| Workload | Previous fixed ms | New fixed ms | Speedup | Previous supplied ms | New supplied ms | Speedup | New supplied / ordinary |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2,048 max, bidirectional MHA64 | 12.83 | 8.74 | 1.56× | 12.86 | 8.59 | 1.57× | 1.37× |
| 2,048 max, causal GQA128 | 14.27 | 10.01 | 1.48× | 14.32 | 10.06 | 1.48× | 1.43× |
| 8,192 max, causal MHA128 | 45.97 | 29.66 | 1.57× | 50.68 | 32.59 | 1.55× | 1.60× |
| 8,192 max, bidirectional GQA64 | 48.82 | 31.43 | 1.55× | 53.29 | 32.84 | 1.62× | 1.71× |

Both fixed and supplied modes used the same packed length profiles as the [batch-16 study](fa4_packed16_performance.md). Q, K and V were identical between the old and new implementation in each comparison, including the upstream gradient and supplied logits. Training runs forward plus backward with all inputs requiring gradients. Times are medians of six CUDA-event blocks of four warmed CUDA graph replays on Torch 2.15.0+cu132. Speedups are medians of paired latency ratios. The final column comes from a separate same-build run interleaving ordinary attention with both sink modes. Laptop clocks were unmanaged.

One sustained-length batch held all 16 sequences between 2,048 and 4,096, totaling 49,152 tokens. Bidirectional MHA128 with a supplied sink took **107.59 ms** versus **175.69 ms** previously (1.60×). The original packed GQA128 [129,257] case measured 1.07× and dense MHA64 at 1,024 measured 1.34× with a supplied sink. Throughput at model level and on other SKUs remains unmeasured for this change.

## What changed

The previous backward made three passes over the real attention scores. The first prepared the centered softmax derivative, the second computed dQ and the third computed dK and dV. Isolated CUDA-event blocks on the old preparation kernel measured 4.9 ms at D64 and 5.1 ms at D128 in the 2K batch profile. Tile size and reduction work both mattered. Larger query tiles reused the same KV rows across more queries. A single reduction now returns the maximum score together with a derivative from its winning key. A tie-break on the derivative makes that choice consistent across lanes when several scores are equal, including zero-scale attention.

For long launches, each key tile reuses its score derivatives for all three gradients. It owns its dK/dV output and adds its dQ contribution into an FP32 buffer. A final kernel applies the scale and writes BF16 dQ. Fusion requires a query extent of at least 4,096 (packed total or dense sequence length), host Q and K length bounds of at least 512 and deterministic algorithms off. The deterministic path gives each query tile exclusive ownership of dQ. Short calls use the separate gradient passes. Intermediate lengths can benefit from the larger preparation tiles without allocating the dQ buffer. Schedules are chosen from host shape information, without on-device length reads or online timing.

Backward still computes the real-key conditional mean relative to an anchor, preserving the small gradients covered by the [numerical regressions](fa4_training_stability.md). We also tested retaining a full-width FP32 conditional mean from forward. Saving that state added 264 or 520 bytes per query/head at D64 or D128, and exposed cancellation risk for opposing values. The delivered kernels retain the original forward state.

## Memory and qualification

The fused dQ buffer uses four bytes per Q element, temporarily during backward. For the 49,152-token D128 MHA workload, that is **192 MiB**. Peak PyTorch allocation above the warmed live baseline changed from **393.0 MiB** to **585.0 MiB**. On all three memory probes, live allocation returned to its starting level after four training calls with their gradients released.

Each supported Torch stack on the 5070 passed **41 GPU tests** and **21 multi-seed sink comparisons** against chunked FP32 autograd. Worst relative L2 was 0.002335 for O, 0.002452 across dQ/dK/dV and 1.441e-05 for dSink. The four added tests exercise a query spanning multiple key tiles, fully masked rows, a nearly saturated one-key gradient, replay with changed offsets, and exact repeatability with deterministic algorithms enabled at D64 and D128. The same-build benchmark also checked the forward and every requested gradient on the timed long inputs. Device memory-access instrumentation on this WSL host retains the limitation documented in the numerical qualification.

## Reproduction

Use Torch 2.15.0+cu132 and the pinned RTX requirements. Extract the two wheels into separate import roots containing `rtx/__init__.py`. Use the previous corrected build (`dist/rtx-fa4-qualified`) as the baseline and the optimized build as the candidate.

```bash
python benchmarks/bench_fa4_sink_training.py --baseline /path/to/qualified --candidate /path/to/optimized \
    --suite sink16 --modes fixed supplied --phases training --pairs 3 --replays 4 --output /tmp/sink-paired.json
python benchmarks/bench_rtx_fa4.py --rtx-source /path/to/optimized --suite sink16 --replays 4 --output /tmp/sink-overhead.json
python -m pytest -q tests/test_fa4_*.py
```
