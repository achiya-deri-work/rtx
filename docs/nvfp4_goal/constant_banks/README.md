# Pack both H128 weight banks at a fixed outer scale

[Registered path, autotuning and 18 matched runs](../e36/README.md) follow this original probe. The reproduction commands below now use the registered operator.

**The 36-expert case passes both gates on both 5090s with this alternative precision policy.** Each card cleared both thresholds in all four groups against full MXFP8. At unchanged precision the kernel itself saves roughly 4% in forward. The [dynamic-scale scorecard](../coverage.csv) still counts this case as a miss.

| GPU | Comparator | Forward | Backward | Together | Min forward group |
|---|---|---:|---:|---:|---:|
| [0](bankfull0.json) | MXFP8 | 1.386× | 1.666× | 1.575× | 1.385× |
| [1](bankfull1.json) | MXFP8 | 1.392× | 1.708× | 1.605× | 1.383× |
| 0 | Previous fixed NVFP4 | 1.038× | 1.003× | 1.014× | 1.037× |
| 1 | Previous fixed NVFP4 | 1.041× | 1.005× | 1.017× | 1.037× |

The timing includes weight preparation for forward and backward, token gathering, SiTU, FP32 combine, the route gradient and all three other gradients. It starts from a supplied balanced assignment. The shape is 7,680 tokens, D768, H128, top 6, capacity 1,280. Forward and backward use separate CUDA Graph replays. Comparisons use the schedules from the [dynamic overlap study](../overlap/README.md). Each of the four groups contains four 12-replay samples per arm in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps. Aggregate speedup is the reciprocal of the median group time ratio. The two comparator tests are independent. The key `mx` in the raw fixed comparison denotes the previous fixed implementation.

## What changed

A grid of 512-thread blocks packs both gate/up and down weights. Each block writes both orientations of a 64×64 tile, with one warp per 16×16 square. Other blocks compute the X row equalizers. A short final reduction still runs. The constant multiplier allows folding the scale arithmetic into multiplication by 256 or 1024/6 and an exponent adjustment on decode. Both 4 and 6 remain live candidates. The outer weight multiplier is 2⁻¹⁰. Magnitudes above 1.75 exhaust the /4 scale range and above 2.625 exhaust both ranges. The input scale still adapts.

[Exploratory screen on GPU 1](banks1.json), forward µs from the reverse sweep. Only E36 received the full independent comparisons above.

| E | Tokens | D | Top k | MXFP8 | Dynamic NV | Previous fixed | Joint fixed | MX / joint |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4,096 | 512 | 4 | 52.12 | 48.06 | 45.81 | 42.22 | 1.23× |
| 32 | 8,192 | 512 | 4 | 89.33 | 73.67 | 74.47 | 70.36 | 1.27× |
| 36 | 7,680 | 768 | 6 | 165.00 | 124.92 | 123.70 | 118.10 | 1.40× |
| 64 | 4,096 | 1,024 | 8 | 177.02 | 148.78 | 143.42 | 141.67 | 1.25× |
| 128 | 8,192 | 768 | 4 | 187.04 | 179.88 | 161.94 | 158.73 | 1.18× |

At E128, most of the improvement comes from dropping the dynamic weight scan. At E32 both forward and backward still miss. Even the fastest screen at 4K needs to save about 3.6 µs more in forward and 21.5 µs in backward.

## Checks and limits

The original prototype temporarily replaced the overlap launcher within its process. The registry, caches used for tuning decisions and production precision policy are unchanged. The scale check covers all 32,640 nonnegative finite BF16 magnitude codes and all 119 normal positive E4M3 scale codes. Two grid arrangements matched existing fixed scales, outputs of the X scan and packed bytes at five input standard deviations from zero to 5. Three more compiled draws per shape matched the prior fixed outputs, four gradients and CUDA RNG state exactly. The numerical screen compares against a floating-point reference. Timing after these tests uses the final random draw and the same routing indices. Magnitude checks against the fixed reference establish implementation agreement even at saturation. See the [follow-up](../e36/README.md) for the matched training comparison against dynamic weights.

From the checkout root, use fresh output paths and an idle card.

```bash
out=$(mktemp -d)
python -c 'from benchmarks.probe_eden_pack import scale_check; print(scale_check())'
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.probe_situ_constant_banks "$out/banks1.json" 1 3 6 0 5
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.probe_situ_constant_banks "$out/bankfull$gpu.json" 1 --full
done
```
