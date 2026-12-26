# E128 QK gradient packing and router precision

[Training measurements](steps.csv) · [Validation by step](validation.csv) · [Packing screen](packing.csv) · [Protocol](protocol.md)

## Coalescing QK gradient stores

The original inverse RoPE kernel packs two orientations of the QKV gradient. Each lane writes eight bytes for one channel to the weight-gradient operand. Grouping two or four consecutive sets of 16 tokens gives adjacent lanes 16 or 32 contiguous bytes to write together. The numerical operation, including the order of affine-gradient summation, stays fixed.

| Pool | Tiles | Original µs | Grouped µs | Zero stress µs, original → grouped | NVFP4 update ms, original → grouped |
|---|---:|---:|---:|---:|---:|
| [32K](tiles32.json) | 2 | 257.91 | 255.58 | 291.70 → 255.26 | 32.470 → 32.479 |
| [64K](tiles64.json) | 4 | 525.08 | 510.89 | 589.97 → 509.75 | 60.753 → 60.754 |

The first two timing columns measure packing on all four layers' captured inputs from update 268, taking the median across layers. The grouped schedules also use the zero-safe MS-EDEN reciprocal. On [GPU 1](live1.json) and [GPU 0](live0.json) only 0.09–0.11% of incoming dQ elements were zero. Fewer than 0.00001% of incoming dK and dV elements were zero. The zero-heavy synthetic inputs overstate the benefit for this model. The [32K](sweep1.json) and [64K](sweep0.json) screens also tried vector writes for norm gradients, different loop unrolling and different traversal orders.

The grouped schedules matched all original training triplets and validation checks in both precisions. The generated graphs used the requested tile counts. The small isolated gain did not yield a measurable complete-update improvement. Keep the original schedule as the baseline.

## BF16 router projection

The next comparison holds the grouped QK schedules fixed and changes one router setting for both NVFP4 and MXFP8. The original router uses FP32 matrix multiplies. The existing `bf16_fp32` option uses BF16 input and weight operands for the 768 → 64 projection, returns FP32 and uses BF16 products in the projection backward. The expert dot product and Sinkhorn still use FP32. This changes routing decisions and the training trajectory.

| Pool and router projection | MXFP8 ms | NVFP4 ms | NVFP4 targets/s | F+B | Update | Peak MiB MX / NV |
|---|---:|---:|---:|---:|---:|---:|
| 32K FP32 | 40.907 | 32.479 | 1,008,891 | 1.336× | 1.259× | 7,505 / 5,810 |
| [32K BF16 → FP32](router32.json) | 39.887 | 31.386 | 1,044,016 | 1.350× | 1.271× | 7,120 / 5,617 |
| 64K FP32 | 77.284 | 60.754 | 1,078,714 | 1.314× | 1.272× | 13,286 / 9,916 |
| [64K BF16 → FP32](router64.json) | 75.655 | 58.839 | 1,113,824 | 1.333× | 1.286× | 12,517 / 9,533 |

NVFP4 throughput improved 3.48% and 3.25% against the respective tiled controls. MXFP8 gained 2.56% and 2.15%. The paired complete-step ratios ranged from 1.268× to 1.277× across the four timing groups at 32K, and from 1.273× to 1.289× at 64K. At the measured MXFP8 times, NVFP4 needs to save another 0.704 and 0.643 ms respectively for 1.30×. Setup peak allocations include compilation. Forward plus backward at 32K rounds to 1.350× from 1.34981×.

The router policy comparisons come from separate processes. Each process interleaves its two training precisions on the same GPU. Both use four D768 causal blocks, 512 targets per sequence, BF16 SDPA, 128 H128 experts with top-4 routing, one shared H512 expert and Muon plus AdamW. Initialization, input bytes, optimizer, expert schedules and the routing algorithm match. Validation uses each training precision.

| Pool and training precision | Step 524 loss FP32 router | BF16 projection loss | Accuracy change, pp |
|---|---:|---:|---:|
| 32K MXFP8 | 0.89714 | 0.89672 | +0.032 |
| 32K NVFP4 | 0.91933 | 0.91958 | +0.006 |
| 64K MXFP8 | 0.78563 | 0.78571 | −0.001 |
| 64K NVFP4 | 0.81026 | 0.81092 | −0.053 |

The largest endpoint loss change was +0.00066. This is one seed over 524 updates. Keep the BF16 projection optional until a longer multi-seed comparison at matched tokens and time confirms the quality tradeoff. The current results leave the larger gap between training precisions open.

## Longer comparison

The [three-seed results](learning/README.md) cover 3,000 updates per arm at 32K and a separate matched-time comparison. All three Muon seeds and two AdamW seeds improved at equal GPU time. At equal tokens the mean AdamW loss rose by 0.00118. Keep the BF16 router projection optional. The common BF16 evaluation always uses FP32 routing.
