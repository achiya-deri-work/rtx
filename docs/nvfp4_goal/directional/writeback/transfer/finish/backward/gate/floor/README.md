# E32 backward with fused input-gradient scaling

**Fusing the dX scale calculation into the gate/up operand kernel improved backward in all 32 groups.** Complete isolated layer updates gained 0.46–0.62% on average per GPU and size. This is an experimental schedule for the [previous prepacked E32 path](../README.md). Its numerical checks cover Torch 2.15.0+cu132 and SM120.

| Tokens | GPU | NVFP4 backward µs, previous → fused | Backward gain | Update gain | F / MX | B / MX | F+B / MX | Update / MX |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 0 | 75.68 → 73.98 | 2.09% | 0.60% | 1.449× | 1.182× | 1.278× | 1.114× |
| 4,096 | 1 | 73.75 → 72.25 | 1.99% | 0.51% | 1.434× | 1.160× | 1.260× | 1.108× |
| 8,192 | 0 | 129.78 → 127.86 | 1.58% | 0.46% | 1.452× | 1.408× | 1.422× | 1.222× |
| 8,192 | 1 | 125.96 → 124.07 | 1.63% | 0.62% | 1.440× | 1.434× | 1.437× | 1.230× |

The 8K phase targets passed in all 16 groups. Backward at 4K missed in all 16. With measured MXFP8 medians of 87.34 and 83.92 µs, the target budgets are about 64.70 and 62.16 µs. Another 9.29 and 10.09 µs would be needed. The exact thresholds apply to every group. Use these same-run comparisons for the incremental gain since the MXFP8 control also varies across trials.

At 4K every complete update group beat previous NVFP4. At 8K only eight of sixteen did. Clipping and AdamW remain sensitive to [construction order](../README.md#why-the-update-result-changed-sign). The forward arithmetic is unchanged. All comparisons use one D512 layer, 32 H128 SiTU experts, top four, supplied routes and an incoming FP32 gradient. MXFP8 covers all six expert products. Both NVFP4 schedules use optimizer-prepared directional weights. The update includes clipping, AdamW and preparation. Router, shared expert and trainer overhead are outside this measurement.

[Paired group ratios and p50, p95, p99](timing.csv) · [Balanced results](balanced.csv) · [Protocol](protocol.md)

## One less launch

Previously, the gate/up operand kernel published two factors. An Inductor kernel multiplied them and divided by each routed row's equalizer. The [new CuTe kernel](../../../../../../../../../benchmarks/situ_floor_restore.py) computes this vector in a prefix of the dX scale-rounding threads. Each such thread computes the gradient scale from the same peak and reads the weight scale directly. No thread needs a scalar written by a peer CTA. The dX and dW products consume the completed grid's outputs. The kernel starts the expert-local input transpose before the scale CTAs, using the existing 32-column tile at 4K and 64-column tile at 8K.

The first division variant changed an input gradient by 1.91e-6. We rejected it. Inline PTX `div.full.f32` matched the compiled pointwise calculation on the tested inputs. This targets the observed compiled arithmetic. An eager FP32 division or another compiler version can round differently. The saved activations, 4/6 decisions, RHT16, MS-EDEN correction and Philox draw indices are unchanged.

| GPU | Tokens | Gate preparation through first product start, µs | Entire profiled backward span, µs |
|---:|---:|---:|---:|
| 0 | 4,096 | 10.88 → 9.79 | 75.15 → 74.14 |
| 1 | 4,096 | 10.85 → 9.66 | 73.30 → 72.40 |
| 0 | 8,192 | 21.10 → 19.49 | 128.45 → 127.28 |
| 1 | 8,192 | 20.43 → 18.67 | 125.76 → 123.44 |

[Separate profiler replays](windows.csv) confirm 18 → 17 launches. The intervals are medians from 26 repetitions after four warmups. Overlapping kernel times cannot be added to estimate latency. At 4K the largest remaining intervals are the hidden-gradient product, down dW and derivative together at 17.2–17.6 µs, the two final products and token sum at 14.7–15.3 µs, and incoming gradient preparation at 14.0–14.3 µs. Further large gains require changes across several of these intervals.

## Alternatives and checks

- The [24 incoming-gradient variants](dy.csv) tested shared-memory transposes, FP32 butterfly pairs, corrected division for zeros and packed scatter stores. A 4K warm result of 12.36 µs versus 14.14 µs disappeared in the [compiled screen](screens.csv). The best alternative took 75.73 µs versus 75.70 µs for the original backward. The 8K screen moved by less than 0.1%. Keep the original implementation.
- Rearranging partner stores alone saved at most 0.15 µs in the two 4K screens. The selected fusion uses the original tile sizes. The down-gradient operand grid keeps its original order.
- The first 16-column experimental dY tile could index outside its shared row. Reducing the XOR mask fixed it. [Tile tests](../../../../../../../../../tests/test_situ_floor_dy.py) check coverage and exact replay. All 24 variants matched bytewise for five gradient ranges including signed zeros. The dY alternatives stay outside the selected path.
- [Fused operator tests](../../../../../../../../../tests/test_situ_floor.py) compare every packed tensor and the final FP32 factors bytewise against the original pack plus compiled division at both sizes. Graph replays change keys, signs, scale arrays and equalizers. The paired driver also checked the output and four gradients against the FP32 screen, matched three changing updates and RNG progression exactly, verified state equality at group endpoints and checked range flags.
- [Compute Sanitizer summary](sanitizer.txt) records 44 CUDA API diagnostics from requests for newer driver entry points. The original scatter kernel alone reproduced the same counts. Device memcheck with `--report-api-errors no` reported zero errors for the dY replay and fused-factor tests. Unfiltered API checks remain noisy.

## Reproduction

Run `python -P -m benchmarks.report_situ_floor` from the repository root to rebuild the archived CSVs. The [initial profiler source](initial_profile.py.txt) preserves the fingerprint from the exploratory runs before a dictionary formatting change. The audit accepts that fingerprint for the initial profile and screens only. The [full reproduction script](reproduce.sh) uses the current version. Run it with Bash from the root on two idle HOME RTX 5090s, Torch 2.15.0+cu132, CUDA 13.2 and CuTe DSL 4.9.

Each timed process used four interleaved groups separated by four seconds. Four observations per arm per group averaged six complete updates apiece, with a 256 MiB sweep outside the clocks. Each device and size ran in two fresh processes reversing graph construction while keeping the timing sequence fixed. Ratios are geometric means of the two median group ratios. Times are geometric means of the two pooled medians. The initial order and its reversal have equal weight. No public dispatch, training recipe or dynamic-weight score was changed.
