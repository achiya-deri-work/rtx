# Should we prepare shared expert Hadamard weights in the optimizer?

**Keep the shared expert transform fused into backward at 32K.** Across all four blocks the median paired saving from supplying the transformed weights for free was 2.26 µs on GPU 0 and 5.91 µs on GPU 1. Those differences are roughly 0.009% and 0.021% of the [measured full training steps](../README.md). Computing the transforms in eight standalone launches instead cost 9.42 and 8.11 µs extra. The small savings are sensitive to timing variation. These are isolated operand measurements. They do not measure a fused optimizer implementation.

## Where the weight work remains

The optimizer already publishes both 4/6 orientations for 150,994,944 routed weights. The routed backward uses MS-EDEN on live gradients. For dW the two Hadamard transforms act on the token dimension of activations and gradients. There is no weight operand in dW. See the [routed operand map](../../README.md#what-stays-in-backward).

The four shared H512 experts contain 4,718,592 weights. In this path the dX calculation rotates the decoded packed weight and the corresponding gradient with the same signs. The [shared kernel](../../../../../../rtx/kernels/situ_partner_tile.py) applies signs and RHT16 to the weight and fits new codes. The MS-EDEN correction consumes the current gradient and therefore stays in backward. A producer preparing weights earlier would need the matching random signs and forward codes. Swapping the rotation to the master weights would change the existing rounding sequence.

Across the eight shared grids, only 1,152 of 58,496 CTAs transform weights. Another 40,960 transform activation operands and 16,384 round gradient scales. These CTAs have different costs. The grid counts explain why moving the entire measured kernel to the optimizer is unrealistic.

## Results

Times are microseconds for all four shared branches. Each row reports p50, p95 and p99 of 16 windows of 64 CUDA Graph replays. The paired column uses the median of four within-group differences. Positive values save time.

| GPU | Work | p50 | p95 | p99 | Paired saving |
|---|---|---:|---:|---:|---:|
| 0 | Original fused kernel | 281.42 | 285.94 | 286.54 | — |
| 0 | Weights supplied for free | 277.35 | 281.17 | 281.38 | +2.26 |
| 0 | Separate weight launches | 289.18 | 293.32 | 293.40 | −9.42 |
| 1 | Original fused kernel | 263.14 | 268.11 | 268.84 | — |
| 1 | Weights supplied for free | 259.80 | 262.18 | 262.71 | +5.91 |
| 1 | Separate weight launches | 273.61 | 275.91 | 276.08 | −8.11 |

Both alternatives reproduced every output byte for two different draws per kernel before timing. With free weights, all eight group medians improved, by 0.03–10.06 µs. Separate launches lost in all eight groups. The synthetic data, fixed draws during replay, omitted surrounding GEMMs and possible code generation differences limit extrapolation. At smaller local token counts the weight fraction increases.

[Method](protocol.md) · [GPU 0](gpu0.json) · [GPU 1](gpu1.json) · [Probe](../../../../../../benchmarks/probe_situ_shared_rht.py)

Use the [same environment](../../../method.md) from the repository root on idle HOME GPUs.

```bash
set -e
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.probe_situ_shared_rht "$out/gpu0.json"
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.probe_situ_shared_rht "$out/gpu1.json" --reverse
```

## Current shared-expert kernels

[GPU 0](refresh/gpu0.json) and [GPU 1](refresh/gpu1.json) repeated the same four-shared-branch probe after the changes to SiTU backward. The median within-group savings from omitting the weight transform were 2.71 and 6.22 µs. Issuing it separately added 8.68 and 8.07 µs. All eight groups favored the fused path over separate kernels. The omitted work is an upper bound for this isolated comparison. No optimizer change was made. The original and current records retain separate source digests.
