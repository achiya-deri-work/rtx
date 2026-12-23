# Autotuning reprofile · 22 December 2026

[Subsequent fixes and qualification](block_qualification.md) · [Recorded measurements](block_reprofile.json.gz) · [Earlier five-model profile](block_startup_profile.md) · [Follow-up experiments](tuning_followup.md)

The 303M improvement reproduced. Its automatic plan ran at 1.619× tuning disabled. The 1B plan still failed the per-tensor qualification gate. Dense512 chose a slower saved-MLP schedule. The largest remaining costs on repeat runs are in preparing executable kernels and compiled graphs after the winner lookup completes.

## Training block replay

| Model | Tokens | Off ms | Tuned ms | Off / tuned | Four groups | Worst tensor relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| Dense512 | 2,048 | 0.403 | 0.364 | 1.108× | 1.107–1.109× | 0.408% |
| Dense1024 | 8,192 | 3.292 | 2.938 | 1.121× | 1.118–1.123× | 0.419% |
| Packed MoE512 | 4,096 | 2.545 | 1.019 | 2.497× | 2.422–2.498× | 0.584% |
| 303M MoE | 30,720 | 16.776 | 10.360 | 1.619× | 1.618–1.620× | 0.334% |
| 1B MoE, 100M active | 25,600 | 41.460 | 13.385 | 3.097× failed | 3.097–3.098× | 2,867% |

The 1B block passed a combined parameter-gradient check on both batches at 0.802% and 0.984%. Looking separately at each parameter exposes a 28.67× relative error on the small router score bias, 29% on logit scale and up to 9.00% on a single expert projection. The separately compiled prefix showed 20 and 33 changed token sets. Changing attention alone reproduced those counts. With the reference attention held fixed, changing the router alone produced zero changes on these two batches. The previous [six-batch probe](tuning_followup.md#hard-routing) showed that attention alone is insufficient in general.

The fresh 1B search selected the same attention, affinity, routing, expert and shared MLP configurations as the prior selective run before its forward overrides. The earlier **2.656×** constrained result passed qualification and remains a separate diagnostic. No override was applied here.

## Time through first replay

All times below are seconds. FFN includes routing and routed experts. The first capture can trigger separate shared-MLP tuning. Further refinement includes challenger compilation, correctness checks and timing. Cold includes final graph setup and minor overhead. Reload includes lookup and preparation in a separate process sharing the same caches.

| Model | Attention | FFN | First capture | Further refinement | Final graph | Cold | Lookup | Reload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense512 | 7.29 | 31.81 | 2.20 | 3.22 | 0.23 | 44.77 | 0.269 | 4.99 |
| Dense1024 | 9.16 | 20.60 | 1.79 | 3.48 | 0.29 | 35.68 | 0.270 | 10.01 |
| Packed MoE512 | 7.62 | 29.22 | 23.95 | 9.74 | 2.71 | 73.63 | 0.151 | 19.33 |
| 303M | 9.19 | 39.04 | 7.22 | 12.68 | 3.03 | 71.20 | 0.147 | 18.85 |
| 1B | 10.30 | 38.02 | 38.43 | 18.16 | 4.34 | 109.64 | 0.143 | 21.96 |

Shared MLP tuning accounted for 11.08 s of the packed first capture and 14.35 s of the 1B first capture. Each confirmed an improvement. Dense1024, 303M and 1B kept their independent component winners. The remaining two promotions were small.

- Dense512 used an extra 24.75 MiB across eight layers for the saved MXFP8 recipe. Its confirmation improved 366.31 to 362.96 µs per block.
- Packed MoE512 switched attention schedules and improved 1,062.58 to 1,056.97 µs in confirmation.

Charging the measured further-refinement time against these internal improvements gives roughly 120k and 217k steps, respectively, to break even across eight identical layers. This estimates the whole-block search after the first capture. It excludes component tuning and assumes linear scaling across depth. It does not measure a full trainer or the incremental cost of full versus selective refinement.

## Remaining cache work

The separate nine-image skewed pack reused the same previously verified Quick winners, compiler caches and static objects on GPU 1. A fresh process with 36 object hits reached a graph in 8.86 s versus 13.70 s with object reuse disabled. The 64-replay means were 1.004 and 1.003 ms. The remaining 26 CuTe requests consumed 3.44 s in preparation.

| Requesting functions | Calls | Inclusive wall seconds |
|---|---:|---:|
| Quota kernels | 10 | 1.177 |
| Other routing, including top-k and quantile | 5 | 0.368 |
| Joint expert recompute | 1 | 0.491 |
| Expert quantization | 2 | 0.479 |
| Expert route gradient | 1 | 0.328 |
| Other expert movement, packing and reduction | 7 | 0.599 |

These intervals include the Python front end, IR, instrumentation, compiler passes and backend. They overlap the exclusive compiler categories. The trace covers preparation before capture, where 32 objects were reused. Four more were reused during graph setup. Reusing an object also has a cost, so these times are opportunities, not projected savings.

## Why Dense512 slowed down

The current saved-MLP search ended after three trials with `predicted_confirmation_cost`. The earlier search reached a faster configuration on trial four. The two searches made the same first three proposals. Both full plans chose attention 27 and the saved MXFP8 recipe. The saved MLP winner changed from `299aee823a69ecf3e55242cb` to `6df26f3398342a04692417cb`.

A direct experiment replaced just the selected MLP configuration in the current plan with the earlier one, using the same module, weights, input, upstream gradient, activation budget and compiler options. On GPU 0 the current choice took 0.3640 ms and the earlier choice took 0.3459 ms, **1.052×** throughput. All four timing groups agreed and the largest tensor difference was 0.0119%. The two configurations differ in multiple kernels including ping-pong scheduling and backward overlap. This isolates a selection loss without attributing it to one kernel.

The most targeted tuning change to try next is to protect a distinct saved-MLP alternative before the conservative shared-MLP stop can take effect. Keep the shared expert confirmation protection and retest both paths. A separate correctness priority is to compare the complete 1B plan with the unmodified reference across multiple batches before accepting it. Comparing only to the component winners leaves the original routing discrepancy undetected.

## Measurement scope and reproduction

The two local RTX 5090s ran Torch 2.15.0+cu132, CUDA 13.2 and CuTe DSL 4.9.0 on the working tree based on `85452cb`. GPU 0 ran both dense cases and 1B. GPU 1 ran packed MoE and 303M. Both devices were idle before launch. The archive includes a source fingerprint, stage intervals, per-family journals, winning configurations, paired samples and replay checks. Each workload used an independent winner directory and compiler paths. These are single cold and reload observations. Background compiler caches outside the isolated paths may affect startup.

Use the [five-model fixtures](model_autotune.md) and [isolated environment](block_startup_profile.md#reproduce). The main table uses Quick, full refinement, four block challengers at most, 128 MiB extra activation budget across depth, BF16 dW alternatives disabled and optional object reuse off. Set a fresh root and the corresponding compiler paths per model. Run these commands in separate processes.

```bash
python -m benchmarks.profile_block_startup "$model" "$root" cold --ready --refinement full
python -m benchmarks.profile_block_startup reload "$model" "$root" reload --diagnostic
```

The graphs run a complete training block including backward. Embeddings, optimizer, data delivery, convergence and whole-stack execution are outside scope. Speedup is the reciprocal median of within-group candidate/control latency ratios over ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. All outputs, input gradients and individual parameter gradients must match within 1% relative L2 on two input and upstream gradient pairs. Each arm also has to match fresh execution of its own compiled function. Diagnostic mode keeps failed comparisons visible.

For the separate nine-image workload, follow the [object reuse procedure](tuning_followup.md#reproduce) with `moe512-skew`. The profiler now records the calling factory and duration of each CuTe compilation under `cute_requests`. The `dense_swap` entry in the archive contains both schedules in current and previous order, plus the paired timing and checks.
