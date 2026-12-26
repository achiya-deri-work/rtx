# Separating the SiTU weight gradients

[Summary and intervals](summary.csv) · [Individual seeds](seeds.csv) · [Original replay](../README.md) · [Full training with BF16 dW](../../situ_dw/README.md)

The down weight gradient gave the larger early improvement. At the middle checkpoint both groups contributed about equally. MXFP8 recomputation of both groups recovered 73% and 78% of the corresponding BF16 changes in the mean. At 2,800 all intervals included zero.

| Weight gradients substituted | After 500 | After 1,500 | After 2,800 |
|---|---:|---:|---:|
| Gate and up, BF16 | −44.9 (4/4) | −20.4 (4/4) | +2.0 (1/4) |
| Down, BF16 | −90.9 (4/4) | −21.2 (4/4) | −2.1 (3/4) |
| All SiTU, BF16 | −140.6 (4/4) | −35.2 (4/4) | +0.1 (2/4) |
| All SiTU, MXFP8 | −102.2 (4/4) | −27.4 (4/4) | +8.9 (2/4) |

Entries are mean changes in common BF16 probe loss in millionths of a nat per byte against the NVFP4 step. Counts indicate improved seeds. The two controls exactly reproduce the original NVFP4 and BF16 dW replays. The 480 measurements include those 192 reruns. They do not add independent seeds.

Every case retains NVFP4 forward and dX. For the mixed gradient, compute the whole local MXFP8 SiTU sublayer at the same input, with its own packed gated product and BF16 preactivations. Substitute its weight gradients at the same incoming derivative. These numbers include the impact of the recomputed operands. They cannot predict the result from substituting just a GEMM and keeping all the original saved operands.

Use the [original snapshots](../README.md) and environment.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_situ_parts "$states" --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_situ_parts "$states" --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.report_tail_situ_parts
```
