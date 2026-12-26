# Dynamic H256 SiTU experts on RTX 5090

Both measured H256 shapes now clear 1.35× against MXFP8 in each direction on both HOME cards. Each layer has 60 experts, D768, H256 and top-4. These are local token counts before routing. Results cover the experts with fixed shuffled assignments, including input dispatch, activation, output reduction, route gradients and dynamic weight packing. They exclude the router, shared expert and optimizer.

| Local tokens | GPU | NVFP4 forward µs | NVFP4 backward µs | Forward vs MXFP8 | Backward vs MXFP8 | Joint vs MXFP8 |
|---:|---:|---:|---:|---:|---:|---:|
| 15,360 | 0 | 303.8 | 589.1 | 1.434× | 1.479× | 1.464× |
| 15,360 | 1 | 298.1 | 571.7 | 1.433× | 1.517× | 1.489× |
| 30,720 | 0 | 505.5 | 1,102.4 | 1.731× | 1.547× | 1.604× |
| 30,720 | 1 | 495.1 | 1,071.3 | 1.728× | 1.568× | 1.619× |

[GPU 0](rowpanel0.json) · [GPU 1](rowpanel1.json) · [P50, P95, P99 and group ranges](scorecard.csv)

## Where the gain came from

The previous forward computed all 768 channels of each expanded expert output before gathering it. The new schedule packs weights first, scatters quantized input with grouped scale writes, then computes and combines one panel of output channels at a time. Every panel reuses the same BF16 scratch after its FP32 weighted reduction on the same stream. Down weights keep their original 1×16 scale groups. A separate copy reorders packed values and swizzled scales into panel order without rounding them again. Timings include this copy. Backward retains the original layout.

Both cards chose the same schedules. With 1,024 slots per expert the gate uses TMA, down uses width 256 and dX uses 384. At 2,048 slots the gate uses ping-pong and both widths are 128. The expanded BF16 scratch alone shrinks from 90 or 180 MiB to 30 MiB. The reordered weight and scale copy adds 6.33 MiB. These are buffer sizes, not peak allocation measurements.

The [prototype](../../benchmarks/probe_situ_row_panel.py) screened five variants on GPU 1 before integration. A [separate paired comparison](row_panel_probe.json) against the previous NVFP4 schedule measured 1.209× and 1.374× forward, 1.018× and 1.005× backward, and 1.083× and 1.121× joint, in increasing token order. The [first integrated comparison](rowpanel_first.json) reused the previous three-candidate MXFP8 winner. The table above uses fresh eight-candidate screens instead.

## Qualification

The [experimental tuner](../../rtx/autotune/situ_experts.py) can select this path for H256 row weights, RHT16 and hidden-space route gradients. Direct scatter needs a full balanced assignment. The original schedule remains available. Each run checked that the second lookup used the cached schedule with zero trials and that tuning preserved the generator. Three fresh seeds changed inputs, weights, upstream gradients and token assignments. Compiled outputs, all four gradients and RNG advance matched the old NVFP4 schedule exactly. [Tests](../../tests/test_situ_row_panel.py) also cover partial gradients and illegal combinations.

The [benchmark](../../benchmarks/compare_situ_row_panel.py) screens eight candidates per format by joint time. NVFP4 uses the first-hit tuner. MXFP8 uses compiled graphs with the original three plans plus five raster or swizzle changes. All eight MXFP8 schedules produced identical outputs and gradients. Candidate counts match, while compile time and screening procedures differ. The MXFP8 control uses MXFP8 for both projections and all four backward products. Its route-gradient estimator differs from the NVFP4 one.

Selected schedules were timed in separate compiled graphs. Each arm has 16 block observations of 12 replays. The order was ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Speedup is the reciprocal median of the four within-group NVFP4/MXFP8 ratios. The table reports pooled median latency separately. Every group passed both thresholds. The lowest forward and backward group ratios were 1.422× and 1.471×.

Run from the repository root with fresh cache paths and idle devices. The two cards use opposite shape order.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_row_panel "$out/rowpanel0.json" "$out/cache0" 0 1 --expanded
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_row_panel "$out/rowpanel1.json" "$out/cache1" 1 0 --expanded
python -m benchmarks.score_nvfp4_goal "$out"
```
