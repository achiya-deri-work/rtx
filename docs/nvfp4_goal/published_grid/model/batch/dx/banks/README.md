# Shared input preparation in H128 training

[Protocol](protocol.md) · [Preparation measurements](preparation.csv) · [Complete NVFP4 updates](updates.csv) · [Matched MXFP8 comparison](precision.csv) · [Stream overlap](overlap.csv)

Both SiTU branches consume the same normalized token. Computing its peak once helped, and letting the routed scatter write packed codes for the shared expert saved more. Both variants reproduced all operand bytes, including scales, on the screened inputs. These are opt-in schedules.

| Model | 4K | 8K | 16K | 32K | 32K preparation µs | Full step ms | Paired speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| E128 D768 top-4 | 1.112× | 1.155× | 1.177× | 1.190× | 214.62 → 180.00 | 34.871 → 34.530 | 1.0097× |
| E64 D1024 top-8 | 1.155× | 1.178× | 1.142× | 1.222× | 351.66 → 287.20 | 45.100 → 44.718 | 1.0084× |

The first four columns compare preparation alone. The complete-step pairs use NVFP4 on both sides. At 32K, sharing only peaks improved preparation by 6.4% on E128 and 4.6% on E64. Sharing codes won on both GPUs. Each full training comparison reproduced all 524 training observations and the five validation checks. The two NVFP4 arms also agreed on the optimizer state and rounding RNG. Forward accounted for most of the difference. On E128 forward went from 12.83 to 12.50 ms and backward from 14.86 to 14.84 ms. E64 went from 15.45 to 15.07 and 23.14 to 23.13 ms.

## E128 against MXFP8

With the reviewed O projection and input sharing, the new complete comparison reached **1.231×** by the ratio of median step times, 42.546 ms for MXFP8 and 34.572 ms for NVFP4. The paired estimate was 1.233× with groups from 1.226× to 1.236×. NVFP4 processed 947,820 targets/s. Reaching 1.30× at this MXFP8 speed needs another 1.84 ms per step. Both formats matched their own archived histories. This test uses one seed. The [three-seed study](../learning/README.md) used the earlier schedules.

## Scheduling the shared branch alongside routing

A synthetic E128 MoE layer with real assignment and repair reproduced outputs, nine gradients and RNG state. Concurrent execution reduced forward plus backward from 4.375 to 4.346 ms for NVFP4 and moved MXFP8 from 5.607 to 5.609 ms. Capture also emitted an AccumulateGrad stream warning. The 0.66% improvement on the NVFP4 layer does not justify a second stream in the decoder without stronger evidence.

## What the step timer measures

The [training loop](../../../../../../../benchmarks/compare_situ_published_model.py) enqueues 32 complete graph replays per timed block. The original end event precedes history conversion and all host logging. Validation occurs between timing groups. Each replay includes the forward accuracy reduction and the gradient norm for clipping. The [earlier E128 trace](../kernels.csv) measured the fused argmax and softmax preparation kernel at 9.38 µs on NVFP4 and 9.25 µs on MXFP8. The fused forward loss and equality reduction took 36.05 and 35.73 µs respectively. These kernels also perform required loss computation. Removing accuracy would only eliminate part of that work.

The separate phase capture in the original [precision run](run0/precision.json) gave median forward plus backward times of 35.509 ms for MXFP8 and 27.409 ms for NVFP4. The optimizer phase added approximately 7.66 and 7.68 ms respectively, including clipping and both optimizer paths. The ratio went from 1.296× to 1.230× within this capture. All 128 experts receive tokens each step even though each token selects four. The model pays for updating all 151M routed parameters. Increasing depth would add more expert banks and more optimizer work.

### Direct measurement of gaps

[Summary](gaps.csv) · [Per-replay events](run0/gaps/intervals.json) · [Training history](run0/gaps/precision.json) · [Reproduction](protocol.md#e128-replay-boundaries)

The instrumented repeat matched all 524 observations and five validation readouts in each format. Each column summarizes 16 blocks of 32 updates on GPU 0. The graph time is the median of block means, matching the block and wall reductions. Each format has 496 within-block intervals.

| Measurement per update | MXFP8 | NVFP4 | Speedup |
|---|---:|---:|---:|
| Graph replay alone | 42.5319 ms | 34.5498 ms | 1.23103× |
| Enclosing GPU timer | 42.5421 ms | 34.5591 ms | 1.23099× |
| Wall time including metric readback | 42.5464 ms | 34.5631 ms | 1.23098× |
| Gap p50 / p95 / p99 | 7.84 / 9.83 / 11.90 µs | 7.84 / 9.83 / 12.14 µs | |

The median time outside replay within the GPU block was 9.48 µs per MXFP8 step and 9.44 µs per NVFP4 step, including both block boundaries. Removing all of it would save under 0.03% of either update. The phase capture in this repeat measured 1.2964× for forward plus backward and 1.2310× including optimizer work. The nearly equal optimizer costs account for the dilution. The experiment measures training steps with GPU-resident data. It makes no claim about checkpoint writes, input pipelines or validation throughput.
