# E128 SiTU panels and step overhead

[Protocol](protocol.md) · [Throughput](steps.csv) · [Timing boundaries](boundaries.csv) · [Kernel screen](screen.csv)

## Training follow-ups

The [three-seed learning study](learning/README.md) compares six precision pairs across Muon and AdamW. At equal GPU time NVFP4 improved held-out loss and accuracy on every late comparison. At fixed data the Muon endpoint missed both margins. The [QKV panel experiment](rotary/README.md) separately measures the effect of consuming the saved projection in smaller chunks in both formats.

## Registered RTX schedule

Use `adjoint="paired_panel"` in the experimental square-weight H128 expert schedule or `adjoint_path="paired_panel"` in a joined dense RHT16 schedule. Both run through the existing SiTU product operator. For aligned D768, the dense path consumes 16,384 rows at a time at H512 and 32K or 64K tokens. With 128 routed experts at H128 and 1,024 or 2,048 slots, a panel contains 65,536 rows. Other shapes and alignments fall back to the parent wide or streamed schedule. The expert path retains the existing scatter hint. The steady-state kernels have no new random draws. The shared derivative uses corrected FP32 division on the panel path.

The same four-block decoder was run with two different schedule choices. Both runs reproduce all 524 loss, accuracy and gradient norm triplets and all five validation checks of the original experiment separately for each precision. NVFP4 and MXFP8 follow different trajectories. Timing uses the [same paired protocol](protocol.md).

| Tokens | Schedule | MXFP8 ms | NVFP4 ms | F+B | Update | NVFP4 targets/s |
|---|---|---:|---:|---:|---:|---:|
| 32K | [Registered panels](update1registered.json) | 39.093 | 30.395 | 1.361× | 1.286× | 1,078,056 |
| 32K | [Independent winners](update1winners.json) | 39.076 | 30.587 | 1.350× | 1.278× | 1,071,299 |
| 64K | [Registered panels](update0registered.json) | 74.889 | 57.049 | 1.354× | 1.313× | 1,148,768 |
| 64K | [Independent winners](update0winners.json) | 74.874 | 57.041 | 1.354× | 1.313× | 1,148,935 |

The [eight-trial searches](tuning.csv) include graph capture and correctness checks. All 32 candidate evaluations succeeded. Cold searches took 16.2–19.6 seconds each. Four separate cache lookups in fresh processes returned the same configurations in 1.1–7.2 ms without additional trials. Times exclude Python process startup. The new context revisions apply only to eligible searches.

At 32K the [standalone routed search](routed1/cold.json) preferred streamed gradients with the unstriped dY tile at 1.238 ms. The same tile with panels took 1.242 ms. With stripes, panels took 1.241 ms against 1.259 ms for streaming. The [shared search](shared1/cold.json) selected panels. Applying both standalone winners to the decoder increased the median update by 0.192 ms. Backward accounted for about 0.20 ms. The decoder shares input codes and uses optimizer-provided weight maxima. The standalone search uses fixed assignments and independent weight preparation. Several tile choices differ, so this comparison cannot attribute the full difference to the hidden panel alone.

At 64K the [routed](routed0/cold.json) and [shared](shared0/cold.json) searches selected panels. The complete decoder times agree within 0.02%. For the [32K learning study](learning/protocol.md) retain the registered schedules in both branches. Use a joint training measurement to decide if a new schedule transfers.

## Four-block D768 decoder prototype

Both precisions use grouped Muon and the BF16 router projection. Each number below comes from 16 interleaved blocks of 32 updates per precision, with the normal benchmark timer. The four group ratios describe run variation. The phase timings at 64K use a separate capture. Across the ordinary and instrumented runs, the recorded training loss, accuracy and gradient norm at every step and all five validation readings reproduced the [previous records](../README.md) within each format. This checks the schedule change. The two precisions have different training trajectories.

| Tokens | MXFP8 ms | NVFP4 ms | F+B | Update | Four groups | Previous update |
|---|---:|---:|---:|---:|---:|---:|
| [32K](update1.json) | 39.094 | 30.398 | 1.362× | 1.286× | 1.283–1.292× | 1.277× |
| [64K](update0.json) | 74.849 | 57.030 | 1.355× | 1.312× | 1.299–1.316× | 1.292× |

The 64K median clears 1.30×. One of the four groups falls just short. At 32K the NVFP4 path still needs to save 0.326 ms at fixed MXFP8 time. Equally speeding up both formats by the same absolute amount would require removing 1.41 ms per step.

## Scheduling change

The SiTU backward hidden GEMM writes FP32 intermediates that its derivative immediately reads. At 64K tokens the full intermediate occupies 128 MiB in each of the routed and shared paths. The experimental schedule alternates the GEMM and derivative on 32 MiB slices, reusing the same scratch storage. It keeps experts whole and preserves the transposed shared operand's full row stride. The isolated pair drops from 404 to 257 µs for routed experts and from 325 to 229 µs for shared at 64K. This is a benchmark option. Library defaults are unchanged.

## Do gaps between steps explain the speedup?

No. The audit measures the same complete updates three ways. Ratios divide the median MXFP8 time by the median NVFP4 time. The wall clock includes fetching metrics once per 32 steps. Training data is resident. Validation, printing and deliberate pauses are outside all three clocks.

| Tokens | Graph only | CUDA block | Wall through readback | NVFP4 graph ms | NVFP4 wall ms |
|---|---:|---:|---:|---:|---:|
| [32K](update1audit.json) | 1.2863× | 1.2862× | 1.2862× | 30.384 | 30.397 |
| [64K](update0audit.json) | 1.3127× | 1.3127× | 1.3127× | 57.053 | 57.067 |

The NVFP4 graph boundaries including copies cost 9.53 and 10.90 µs per step respectively. Wall overhead beyond the CUDA block adds 2.85 and 3.34 µs. No graph host synchronization is required between steps. Even the p99 internal gaps were only 10.14 and 12.29 µs. These clocks do not estimate a different trainer that synchronizes every step for logging.

At 32K the forward and backward advantage of 1.362× drops to 1.286× after the optimizer. Clipping and updates take 6.41 ms for MXFP8 and 6.40 ms for NVFP4. An [earlier depth comparison](../../../banks/scale/README.md) independently found that doubling the number of blocks nearly doubled optimizer time too.
