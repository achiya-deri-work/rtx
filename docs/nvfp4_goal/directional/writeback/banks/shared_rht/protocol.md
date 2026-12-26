# Isolating the shared expert weight transform

Use both HOME RTX 5090s in turn as they become idle. Reproduce the four shared SiTU branches of the E128 decoder at 32,768 tokens with synthetic input bytes and nonzero FP8 scales. The down matrix has shape 768 × 512. Gate and up occupy 1,024 × 768 interleaved rows. Use the same 64 × 64 tile with 256 threads, scale counter offsets, signs, shared memory permutation and 16-row transform as the training graph.

Measure the eight combined operand kernels in isolation using three CUDA Graphs.

1. The original kernel transforms both weight and activation tiles and rounds both gradient scale grids.
2. Supply the transformed weights for free. Omit their tiles from each grid and keep all other outputs. This optimistic diagnostic ignores the cost of creating those operands, coordinating their signs and carrying them across an update.
3. Run the eight weight transforms separately before the eight remaining grids. Use the same kernels for those remaining grids as in the second case. This charges the extra launches and data traffic. Neither change is a full optimizer implementation.

Before timing, check all output bytes on each of two draws of signs and rounding seeds per pair. Invert the reference output bytes before replay to catch stale writes. Keep the generated data and draws fixed during timing. Work on distinct allocations per layer. The graphs omit intervening model work and the products that consume the operands. Moving costs across a full update may shift cache behavior and overlap.

Warm each graph for 64 replays. Use four groups, with four observations per arm per group. Interleave the original and the pair of alternatives in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order. Alternate the pair internally and reverse the assignment on GPU 1. Pause four seconds between groups. Each observation uses eight warm replays and 64 timed replays. Report CUDA event p50, p95, p99 across the 16 window averages and four paired differences of medians. Compare with the [full step duration](../README.md) only as a scale reference.
