# Packing the D512 output projection once per precision

[Protocol and source](protocol.md) · [Backward timings](isolated.csv) · [Shared-read comparison](shared.csv) · [Full updates](summary.csv) · [Timing groups](groups.csv) · [Raw windows](windows.csv) · [Per-seed scores](seeds.csv)

The [early gradient study](../README.md) changed the input gradient of the output projection to MXFP8 for updates 13–160. Its backward still packed both NVFP4 orientations. Only the weight gradient used the packed NVFP4 data. The new benchmark generates just that orientation and overlaps its preparation and GEMM with the MXFP8 input gradient. The forward, weight gradient, optimizer, prenorm, QK norm and attention arithmetic are unchanged.

[Follow-up on all 64 block subsets](blocks/README.md) found two-block schedules that passed every timing group on three new seeds per optimizer. Mean loss improved with one regression per optimizer.

## Independent AdamW confirmation

[Fresh results](fresh.csv) · [Each seed](fresh_seeds.csv) · [Speed groups](fresh_groups.csv)

**The speed held up. The loss improvement was smaller and varied by seed.** The choice of gradient, interval and schedule was fixed before testing seeds 881–883. Each training run used 1,500 updates. All three seeds were evaluated on a new 315,392-target validation window. The raw training bytes are the same as in the earlier study, with new initialization and masking seeds.

| Policy | Loss | Accuracy | Loss using common MXFP8 evaluation | Paired update speed | Slowest group |
|---|---:|---:|---:|---:|---:|
| MXFP8 | 0.51517 | 84.469% | 0.51517 | 1.000× | 1.000× |
| Standard NVFP4 | 0.53277 | 83.945% | 0.53021 | 1.358× | 1.356× |
| NVFP4 with early MXFP8 O dX | 0.52507 | 84.182% | 0.52254 | 1.355× | 1.345× |

The intervention recovered 43.75% of the mean native loss difference from MXFP8, below the exploratory 77%. Its loss changes against standard NVFP4 were −0.01163, −0.01416 and +0.00269. Accuracy improved on the same two seeds. The direction of each change persisted with a common MXFP8 evaluator. Three seeds are insufficient to establish a reliable quality benefit.

Both NVFP4 schedules passed 12/12 groups. The median total wall ratio with the 5.96–6.00 ms state handoff included was 1.354× for the intervention. This excludes compilation, validation, the first 12 steps and explicit pre-run garbage collection. The research harness captures separate graphs and holds multiple model states. Keep standard NVFP4 as the default.

## Where the time went

Each measurement covers both gradients for 8,192 tokens, width 512, on HOME RTX 5090 GPU 1. Times are median microseconds per backward. The numbers in the first table come from one interleaved comparison.

| Path | µs | Relative to original mixed |
|---|---:|---:|
| Standard NVFP4 for both gradients | 26.64 | 1.536× |
| Original mixed, both NVFP4 orientations | 40.91 | 1.000× |
| Column-only NVFP4, serial | 37.01 | 1.103× |
| Column-only, dispatch dW first | 32.77 | 1.264× |
| Column-only, dispatch dX first | **30.24** | **1.353×** |
| Pack dW before forking, dispatch dX first | 31.51 | 1.292× |
| Pack dW before forking, dispatch dW first | 30.71 | 1.332× |

Removing unused work saved 3.90 µs. Overlap saved another 6.78 µs. In a second interleaved comparison the best one-read kernel took 30.74 µs and the best independent vector variant took 31.35 µs. The first winner repeated at 30.29 µs. These timing results favor scheduling the two independent paths early. Sharing a read makes both products wait for the same preparation. The measurements do not isolate how much of the difference comes from that dependency.

## Whole-model replay

Every one of the six optimizer and seed combinations reproduced the [original](../README.md) 1,500-update histories of loss, accuracy and pre-clip gradient norm, development checks, both final evaluation modes and final RNG states. The original graph and new graph were measured in separate runs. Each run had its own interleaved MXFP8 and NVFP4 controls. Speeds compare complete measured updates to the same-run MXFP8 control.

| Optimizer and O dX policy | Median group speed | Slowest group on either clock | Passed | Total wall ratio, median of seeds |
|---|---:|---:|---:|---:|
| AdamW, NVFP4 | 1.3570× | 1.3552× | 12/12 | 1.2840× |
| AdamW, MXFP8 steps 13–160 | 1.3547× | 1.3425× | 12/12 | 1.3549× |
| AdamW, MXFP8 steps 13–1500 | 1.3433× | 1.3412× | 12/12 | 1.3432× |
| Muon, NVFP4 | 1.2552× | 1.2522× | 12/12 | 1.2560× |
| Muon, MXFP8 steps 13–160 | 1.2560× | 1.2474× | 9/12 | 1.2553× |
| Muon, MXFP8 steps 13–1500 | 1.2472× | 1.2434× | 0/12 | 1.2465× |

For Muon the three groups using the intervention reached 1.2474–1.2492× on wall time, up from 1.2398–1.2404×. The nine subsequent groups used standard NVFP4. Host delays of 400–603 ms affected four individual windows across different arms. Total wall ratios retain those delays. Both the removal of these stalls from some runs and their appearance on other arms can materially change the totals. No speedup is attributed to fixing stalls. Incremental peak allocations during setup changed by −3.0 to +1.5 MiB on AdamW and were unchanged on Muon. There is no consistent peak memory benefit.

## Safety checks

An initial prototype used a token width as a scale count and accessed memory outside its scale buffer. The corrected kernel constructs the rounder from the actual scale tensor shape. The corrected column pack and all five overlap schedules passed a Compute Sanitizer memory check with CUDA API reporting off. The unfiltered run reported 44 driver API diagnostics from version queries above the installed driver. A separate memcheck run with API diagnostics disabled passed all four GPU tests, including graph replay of the shared-read and vector variants. Additional graph tests compare both gradients and the operand bytes for alternative packs on changed inputs, including zero rows and tiny values. These are benchmark-local schedules with unchanged public defaults.

## Retuning the active Muon interval

[All 99 schedules](search.csv) · [Full-update replay](replay.csv) · [Every replay group](replay_groups.csv)

Each replay measures the same updates 13–160. Every candidate reproduced the archived mixed training history through update 160 on all four repeats of all three seeds. The isolated search varied quantization vector width, loads and stores, persistent waves, amax and arithmetic implementation, staging, warp layout, raster, ping-pong and launch order. The three leading candidates all launched dX first.

| Candidate | Isolated backward µs | Full-update speed vs MXFP8 | Slowest group | Groups passing |
|---|---:|---:|---:|---:|
| Standard NVFP4 | 26.64 | 1.2559× | 1.2532× | 12/12 |
| Initial column schedule | 30.24 | 1.2466× | 1.2432× | 0/12 |
| 64-bit loads, two waves | 29.27 | 1.2474× | 1.2436× | 0/12 |
| 64-bit loads, six waves, preload | 29.32 | 1.2456× | 1.2407× | 0/12 |
| 128-bit loads, six waves, ping-pong | 29.60 | **1.2484×** | 1.2430× | 3/12 |

The first two isolated times come from the original screen. The last three are selection measurements. The right-hand columns come from the same six-arm comparison including a full MXFP8 control. The fastest mixed schedule in the model still fails nine groups. The NVFP4 control has less than 0.5% median latency headroom over the gate. Keep standard NVFP4 for Muon. The early intervention remains an optional research path.
