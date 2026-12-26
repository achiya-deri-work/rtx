# Search over complete D512 projection schedules

**Final disposition.** Single-call D512 O forward at 4K is an [accepted exception](../../../checklist.md#accepted-performance-exceptions). Eight-call forward and backward at both depths passed. Keep the registered schedule.

[TMA barriers and direct vector stores](commit/README.md) left the registered schedule ahead on combined time. The 32 barrier schedules compiled to eight distinct instruction streams with two possible block sizes.

[Activation and weight packing](xfirst/README.md) compared 29 fresh schedules and matched prepared weights. The existing joint packer remains faster across eight calls.

[Launch settings](launch/README.md) showed that early programmatic launch helps repeated calls. Keep the registered pack signal and GEMM launch.

[Reciprocal and packing layout](reciprocal/README.md) tested 36 schedules per GPU and repeated the strongest single-call choice on both boards. The first direct win did not reproduce.

[Packed output scaling and selection](burst/README.md) tested 32 schedules and audited nine searches on two boards. Keep the current producer and warp-local stores. Neither independently selected nor shared schedules closed the single-call forward gap.

[Redistributing 9,216 packing jobs across 7,168 warps](turns/README.md) improved eight-call forward another 1.33–1.35% with identical arithmetic.

[Private K stages and wider packing](static/README.md) did not consistently beat the registered warp store. D512 O remains below 1.35× forward for a single training call on both boards.

[D512 O warp-local stores](warp_out/README.md) improved forward by 1.5–1.6% against the cooperative NVFP4 pipeline at eight calls per graph. Both 5090s chose the new schedule on trial four. The registered path cleared 1.35× MXFP8 in all eight groups at that depth and missed all eight single-call groups. The gap before graph replay absorbed the 256 ns reduction in GPU kernel span.

[Native BF16 pair decoding and CUDA graph boundaries](native/README.md) reached 1.355–1.373× forward over eight distinct calls in two sessions per board. Single-call forward stayed below target. Grouping one projection and its backward into a single unmarked graph improved NVFP4 by 2.5–12.0% against separate unmarked graphs. The packing arithmetic alone had no consistent advantage.

[Disjoint TMA output buffers and live selection](slots/README.md) reached 1.355–1.357× MXFP8 forward across eight distinct calls. The two-slot compact control reached 1.353–1.356× in those same runs. Single calls reached 1.269–1.286× with the new selections. The repeated-buffer winner ranked 51st and 16th of 52 on the single-call training screens. Keep the incumbent.

[Compact D512 O packing at 4K](compact/README.md) saved 128 ns of median packing time on each card in the single-call trace. Independent replays reached 1.248–1.280× MXFP8 forward with one call and 1.342–1.346× with eight distinct calls. No forward group passed 1.35×. Keep the current dispatch.

[Direct register loads at D512 O, 4K](registers/README.md) matched the TMA kernel span on GPU 0 but lost both eight-call comparisons on each board. The existing two-stage TMA schedule reached 1.328–1.344× MXFP8 forward with eight distinct calls and 1.261–1.300× with one. All groups still missed 1.35× forward.

[Follow-up on packing, math warps and producer costs](supply/README.md) measures the remaining 4K gap with fresh operands and the time available for a fused producer.

The two HOME 5090s selected the same combination in two independent searches per card. One eight-warp packing CTA handles 4/6 quantization of X **or** W within a joint launch. Programmatic dependent launch overlaps GEMM setup. One TMA producer warp feeds a two-stage K128 ring. Eight math warps cooperate on a 128×128 tile, with both K loops unrolled and the next stage prefetched before the last MMA. The epilogue applies the fixed 2⁻¹⁷ factor and uses two 64×64 TMA store buffers. GPU 0 preferred two N tiles per stripe and GPU 1 preferred one. The stripe timings were very close.

## Independent compiled replays

Each comparison uses fresh packing of BF16 X and W, BF16 output and the original BF16 references for backward. Both NVFP4 arms pin the identical cooperative dX, 64×64 dW and dW-first order. The previous control is handoff_4. The [MXFP8 control](../trace/README.md) uses the previously measured dynamic training plan 1. No additional backward work moved to forward.

| Search and GPU | First trial with eventual winner | F vs previous NVFP4 | F vs MXFP8 | B vs MXFP8 | F+B vs MXFP8 |
|---|---:|---:|---:|---:|---:|
| [64 trials, GPU 0](pipepairA0.json) | 60 | 1.028× | 1.300× | 1.439× | 1.400× |
| [64 trials, GPU 1](pipepairA1.json) | 29 | 0.999× | 1.300× | 1.488× | 1.445× |
| [32 trials, GPU 0](pipepairB0.json) | 2 | 1.022× | 1.259× | 1.410× | 1.368× |
| [32 trials, GPU 1](pipepairB1.json) | 3 | 1.015× | 1.302× | 1.456× | 1.420× |

**Time to a useful schedule.** The first trials within 1% of each search’s own best were 60 and 3 on the original cards, then 2 and 2 with the revised opening. GPU 1 already had a near-tie by trial 3. The exact-winner count exaggerates the practical improvement there. These trials measured the opening and the older best-three policy. See the [separate challenge to progressive narrowing](regions/README.md).

The second search used an empty timing journal and promoted both successful stripe configurations to the opening. It added direct vector stores of 2, 4, 8 and 16 elements, paired with the required W permutation. The two searches share the workload. The second tests repeatability and the value of the prior on this shape. It does not measure generalization to a new architecture.

The old and new NVFP4 graphs produced identical outputs, dX, dW and RNG advancement on seeds 711–713. The held-out comparisons use four groups of eight samples in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps and 12 replay pairs per sample. GPU 1 reversed capture and measurement order. Ratios use the reciprocal median of within-group candidate-to-control ratios. Compiled forward improved in 12 of 16 groups against the old NVFP4 graph. The improvement varies across repetitions. No group reached 1.35× MXFP8 forward. Backward changes relative to the old NVFP4 graph reflect timing variation. These are isolated projections.

## What search found

All 192 main trials and 32 neighbor trials passed the tuner checks. The first 64 proposals cost about 35–37 seconds per card including compilation, warmup and measurement. In the second search the winning configuration appeared within five seconds on both cards. Exact cache hits reran zero trials. A separate 4,608-row check retrieved and measured previously successful configurations immediately after the control. All times below are µs per fresh forward in the first search, four calls per graph. Each entry is the fastest tested member of that family. The screens and isolated compiled graphs have different replay overhead.

| Family | GPU 0 | GPU 1 |
|---|---:|---:|
| Joint pack, cooperative TMA | 6.154 | 6.141 |
| Joint pack, cp.async | 6.656 | 6.329 |
| Joint pack, parallel TMA producers | 7.171 | 7.121 |
| Joint pack, ping-pong | 6.661 | 6.653 |
| Separate W and X launches | 7.328 | 6.992 |
| Inline X only | 14.796 | 14.311 |
| Inline W only | 15.875 | 15.359 |
| Inline both | 23.561 | 23.025 |

Inline schedules use the CTA's own K panels and still reserve scratch for the common ABI. They avoid writing and reading the corresponding global packed operand. At 4K × 512 × 512, 128×128 tiles repeat X encoding four times and W encoding 32 times. The screen sampled one point per inline mode. These timings apply to that implementation. The second search's best direct vector stores reached 6.339 and 6.148 µs.

## Usage and scope

The [experimental tuner](../../../../../rtx/autotune/eden_projection.py) accepts the following before compilation or capture.

```python
from dataclasses import asdict
from rtx.autotune.eden_projection import tune_direct_projection
from rtx.experimental_direct_projection import direct_projection

winner = tune_direct_projection(
    x, weight, pipeline_search=True, prepack=False,
    objective="forward", max_trials=8, output_dir=cache,
)
training = tune_direct_projection(
    x, weight, prepack=False, fixed_fwd=winner.config.fwd,
    max_trials=8, output_dir=cache,
)
y = direct_projection(x, weight, **asdict(training.config))
```

Use refine=True and a larger cumulative trial budget to extend the forward search. The integrated training objective can also compare retention policies with prepack=None. Only forward schedules retaining the BF16 inputs use this added space. Saved columns still have to justify their cost with matched backward savings. Other input widths and public defaults are unchanged.

[Schedule constraints](../../../../../rtx/configs/projection_pipeline.py) gate the specialized engines to one wave of SM120 K512 tiles. Persistent ping-pong can cover larger grids. [Search logic](../../../../../rtx/autotune/projection_pipeline.py) checks the measured control, prioritizes compatible neighbors from the journal and interleaves mutations of the three fastest eligible configurations with independent portfolio entries after eight trials. Every third slot continues through the portfolio. It records individual features and parent IDs. [Tests](../../../../../tests/test_projection_pipeline.py) cover legality, cache reuse and the multi-wave case.

Run a new 32-trial comparison with [the benchmark](../../../../../benchmarks/tune_projection_pipeline.py) in a Torch 2.15 cu132 and CuTe DSL 4.9 checkout on idle cards.

```bash
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.tune_projection_pipeline "$out/gpu0.json" --budget 32
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.tune_projection_pipeline "$out/gpu1.json" --budget 32 --reverse
```
