# Does a better down weight gradient need better gate and up values?

[Seed scores](seeds.csv) · [Means and intervals](summary.csv) · [Fresh gate/up control](../parts/README.md) · [Replay protocol](../README.md)

At update 500, BF16 down dW on the saved preactivations retained about 28% of the mean improvement with freshly computed BF16 gate/up. By the middle checkpoint the saved-state variants had little measurable effect. Simply raising precision at the final dW product looks less promising than improving the operands supplied to it.

| Down gradient | After 500 | After 1,500 | After 2,800 |
|---|---:|---:|---:|
| BF16 using freshly computed BF16 gate/up | −90.9 | −21.2 | −2.1 |
| BF16 using saved gate/up | −25.8 | −0.6 | −5.0 |
| MXFP8 using saved gate/up | −17.2 | −1.2 | +0.4 |

Values are changes versus the NVFP4 update in millionths of a nat per byte on the common BF16 probe. All intervals for the saved variants include zero. At step 500 the fresh BF16 version beat the saved BF16 version on four of four seeds. Their paired mean difference was −65.1 with a 95% interval of [−130.6, +0.4]. With only four seeds we cannot establish how much of the difference will persist in longer training.

The production NVFP4 SiTU gate GEMM consumes NVFP4 inputs and weights and saves the resulting preactivations in BF16 pairs. Decode that existing 8×8 tiled layout, apply SiTU in FP32, cast the gated product to BF16 and compute just the down gradient dYᵀZ in BF16 or through the MXFP8 dW operator. Keep the original NVFP4 forward, dX, gate/up dW and rounding draws. The fresh BF16 control from the companion study uses the same derivative and inputs but recomputes gate and up from the source tensors first. Both BF16 cases use BF16 operands. The distinction is the arithmetic that produced those operands.

The test checks each substituted gradient against an independent call to the corresponding reference, and checks exact preservation of the other outputs and RNG. All 384 replay measurements include a repeated unmodified control and the original all-SiTU BF16 dW intervention. Both reproduced exactly. The code still runs the original backward for control purposes, so it cannot demonstrate a speedup.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_saved_dw "$states" --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_saved_dw "$states" --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.tail_saved_dw
```
