# H128 training with weight maxima from the optimizer

With 128 experts and 8,192 local tokens, reading small summaries from AdamW made the NVFP4 forward **1.141× faster** than rescanning the updated weights. The complete expert update improved **1.015×**. Muon on the other card gained 1.070× and 1.005× respectively. The two layouts still need to be packed. The effect depends on the cost of reading weights immediately after the optimizer runs.

This study covers one microbatch per update on the five H128 misses in [the dynamic scorecard](../coverage.csv). All timings include both weight layouts in forward, both weight gradients in backward and an actual master update in a third graph. The optimizer is part of the total only. There is no change to the default trainer, inference, quantization policy or speed qualification of standalone layers.

## Matched measurements

Each cell lists AdamW on HOME GPU 0 then Muon on GPU 1. Both are RTX 5090s. Compare each candidate against its own control on the same board. Crossovers below separate optimizer from device for the 36-expert case. The table uses the joint scan throughout.

| Experts × capacity | Tokens / k / D | Forward vs rescan | Update vs rescan | Forward vs MXFP8 | Backward vs MXFP8 | Update vs MXFP8 |
|---|---|---|---|---|---|---|
| 32 × 512 | 4096 / 4 / 512 | 1.037 / 1.032 | 1.000 / 1.002 | 1.039 / 1.022 | 0.938 / 0.938 | 0.978 / 0.994 |
| 32 × 1024 | 8192 / 4 / 512 | 1.030 / 1.008 | 1.011 / 1.002 | 1.276 / 1.206 | 1.143 / 1.179 | 1.113 / 1.052 |
| 36 × 1280 | 7680 / 6 / 768 | 0.995 / 0.991 | 0.994 / 0.996 | 1.341 / 1.314 | 1.594 / 1.638 | 1.328 / 1.194 |
| 64 × 512 | 4096 / 8 / 1024 | 1.093 / 1.067 | 1.015 / 1.003 | 1.256 / 1.237 | 1.723 / 1.759 | 1.223 / 1.101 |
| 128 × 256 | 8192 / 4 / 768 | 1.141 / 1.070 | 1.015 / 1.005 | 1.174 / 1.127 | 1.817 / 1.835 | 1.202 / 1.080 |

[All p50, p95, p99 timings, ratios and group counts](results.csv) · [AdamW joint scan](jointA.json) · [Muon joint scan](jointM.json)

## Why the gain shrinks

[12 Nsight Systems graph replays per phase on GPU 0](kernels.json). Every forward follows an AdamW update. Values are median kernel times in µs. Scan includes the token equalizer and the final reduction. Pack includes forward and transposed layouts for both weight banks. Spans include the rest of the forward.

| Experts / tokens | Scan before → joint | Pack before → joint | Scatter before → joint | Span before → joint |
|---|---:|---:|---:|---:|
| 128 / 8192 | 59.3 → 11.8 | 46.5 → 73.2 | 12.5 → 12.4 | 186.5 → 162.4 |
| 36 / 7680 | 19.0 → 10.9 | 14.1 → 20.1 | 13.3 → 15.9 | 126.9 → 126.6 |
| 32 / 4096 | 6.3 → 5.5 | 9.4 → 10.5 | 5.2 → 4.5 | 51.3 → 50.8 |

The rescan visits the banks in reverse order to keep the next pack's input warm. The joint scan skips those reads. Increased packing time is consistent with losing cache residency. These traces measure durations, without L2 hit counters. At E128 the pack must read 72 MiB BF16 and produce 40.5 MiB of payloads and scales. That is 1.61 TB/s of logical traffic in 73.2 µs. Actual DRAM bytes can differ. A faster final maximum alone cannot make up the remaining forward gap.

## Implementations

Every method computes the same current tensor factors. A nonnegative maximum is rounded once to BF16, which gives the maximum of the rounded model weights by monotonicity. Each bank uses max(peak, 1e-20) × (1/1536). The BF16 model copies and FP32 masters remain live. The initial summaries are computed once during initialization or restoration. Only the optimizer writes them after that. The private benchmark owns both weights and all state. Passing these summaries across arbitrary external weight edits would be unsafe.

* **Warp** stores one BF16 per 128 weights and reduces the two banks with compiled Torch operations. [AdamW](pubA.json) · [Muon](pubM.json)
* **Block** reduces eight warps in shared memory and writes one rounded maximum as FP32 per 1,024 weights. A two-block CuTe kernel finishes both banks. It cuts the E128 summary allocation from 576 to 144 KiB. Its final reduction alone took 9.7 µs on E128. [AdamW](compactA.json) · [Muon](compactM.json)
* **Joint** reduces the warp summaries alongside the input rows in the same CuTe grid. One warp processes 256 summary values. The two weight maxima and the input maximum are reduced concurrently. This path uses complete H128 banks with E × D divisible by 1,024 and aligned BF16 input. There is no reuse of prior scales or layout across an update.

## 36 experts on both boards

This follow-up uses gate K unroll 1, with both weight packs before the expanded token scatter. The original rescan and the joint scan receive the same schedule in each run. These are independent paired comparisons with the same MXFP8 plan as before. The [smaller block summary with unroll 1 on AdamW](blockGateA.json) reached 1.366× forward and [on Muon](blockGateM.json) 1.342× with the default ordering.

| Optimizer | GPU | MX F µs | NV F µs | F ratio | B ratio | Groups ≥1.35 in F / B | Update vs rescan | Update vs MX |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [AdamW](gateA.json) | 0 | 174.5 | 124.5 | 1.401 | 1.591 | 4 / 4 | 1.002 | 1.338 |
| [AdamW](gateA1.json) | 1 | 171.7 | 123.4 | 1.394 | 1.649 | 4 / 4 | 1.002 | 1.358 |
| [Muon](gateM0.json) | 0 | 165.2 | 123.8 | 1.335 | 1.584 | 0 / 4 | 0.998 | 1.183 |
| [Muon](gateM.json) | 1 | 161.6 | 120.7 | 1.336 | 1.636 | 0 / 4 | 0.998 | 1.199 |

The AdamW speed gate holds on both GPUs when the same expert is used immediately after the optimizer. MXFP8 runs 9–10 µs faster after Muon, which accounts for most of the ratio difference. The added peak writes consumed almost all the saved time in the complete NVFP4 update. These results do not warrant a default change.

### Intervening traffic

Repeating the 36-expert comparison with a 256 MiB FP32 buffer read and rewritten before each timed forward gave the following results. The pressure operation is identical for both arms and is excluded from the times. It approximates intervening memory traffic, without simulating the actual rest of a network or guaranteeing cache eviction.

| Optimizer | GPU | MX F µs | NV F µs | F ratio | B ratio | Groups ≥1.35 in F / B | Update vs rescan |
|---|---:|---:|---:|---:|---:|---:|---:|
| [AdamW](pressureA.json) | 0 | 179.8 | 130.3 | 1.377 | 1.596 | 4 / 4 | 1.003 |
| [Muon](pressureM.json) | 1 | 175.7 | 127.8 | 1.374 | 1.633 | 4 / 4 | 1.001 |

Both formats slowed. MXFP8 after Muon lost more of its immediate-reuse advantage, moving NVFP4 above the ratio gate. Adding traffic is only a diagnostic. The experiment shows why the next check should time the actual block order in a model.

### Standalone control

[GPU 0](layer0.json) and [GPU 1](layer1.json) independently repeated the original dynamic layer timing with the selected gate unroll and pack order, including a full rescan on every forward. The [per-phase results](layers.csv) give 1.284× / 1.294× forward and 1.587× / 1.636× backward. No forward group passed. The combined gain of 1.489× / 1.523× cannot count as two separate wins. The test also compares the selected gate with the original unroll at fixed order and checks output, all gradients and RNG for three seeds. These paired groups average 12 layer replays per observation.

## Method and checks

* HOME SM120, Torch 2.15.0+cu132, CuTe DSL 4.9. The [comparison](../../../benchmarks/compare_situ_publish.py) uses balanced synthetic assignments, one expert layer and one microbatch per optimizer update. The router, shared experts and rest of the model are outside the benchmark. The MXFP8 control uses MXFP8 in both directions. NVFP4 uses square 16×16 weight scales and 4/6 selection, RHT16, paired MS-EDEN and hidden route gradients. Both use the same BF16 model copies at initialization, weights, inputs, upstream gradients and assignments. The [existing schedules](../../../benchmarks/compare_situ_step.py) are fixed before timing. The initial and follow-up schedules are reported separately.
* Clipping uses the FP32 global norm across the two expert banks only, capped at 1. The learning rate is 0.0003 and decay is 0.1. AdamW uses FP32 moments and betas 0.9 and 0.95. Muon uses FP32 momentum, 0.95 Nesterov, separate logical gate and up matrices, five batched BF16 Newton–Schulz iterations and 0.2√D learning-rate adjustment. Both optimizers publish BF16 copies from FP32 masters. Neither control writes unused peaks.
* Each graph is checked against a synthetic FP32 oracle before timing. Minimum cosine across the five original joint cases and all five quantities is 0.9653 for NVFP4 and 0.9978 for MXFP8. For three changing inputs, assignments and gradients, NVFP4 variants match their rescan reference exactly on output, dX, both dW, routing-weight gradient, BF16 copies, FP32 masters, optimizer state, norm and RNG state. Every partial and both scalar factors match a fresh reduction. The rescan comparison also checks the final output, gradients, weights and optimizer state after 120 consecutive updates. Weight changes across steps are real, while the measured inputs repeat. This covers correctness and replay, without establishing convergence.
* Each comparison starts with restored weights, zero moments and 24 warmup updates. The controls are timed in separate pairs against the candidate. Graphs are captured per phase after fullgraph layer compilation. CUDA event timing includes the two phase boundaries in total time. Each of 16 observations per arm averages six updates. Groups are ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. Speedup is the reciprocal median of the four ratios of candidate median time to control median time. A phase must clear 1.35 in every group. The CSV uses 1.0 for descriptive comparisons without a speed gate. Allocation fields in JSON are incremental capture peaks above resident parameters, optimizer state and summaries, including warmup temporaries. They are separate from the persistent summary bytes.
* [Replay tests](../../../tests/test_situ_publish.py) include poisoned partials, zero and tiny values, unaligned buffers, both compiled and eager input scaling, clipping and a Torch AdamW comparison. The original [matrix source](../qkv_source/README.md) remains reconstructible with the updated [reverse patch](../before_row_panels.patch). The temporary reconstruction verified all 90 records and 54,000 steps.

## Reproduction

Use fresh output paths. Run each board's comparisons serially. The following loop uses GPU 0 for AdamW and GPU 1 for Muon and switches for the second matched 36-expert run. The [profile](../../../benchmarks/profile_situ_publish.py) uses 12 iterations of each phase on GPU 0.

```bash
out=$(mktemp -d)
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
for opt in adamw muon; do
  if [ "$opt" = adamw ]; then gpu=0; arm=A; else gpu=1; arm=M; fi
  export CUDA_VISIBLE_DEVICES=$gpu
  python -m benchmarks.compare_situ_publish "$out/pub$arm.json" "$opt" 3 1 6 0 5
  python -m benchmarks.compare_situ_publish "$out/compact$arm.json" "$opt" 3 1 6 0 5 --compact
  python -m benchmarks.compare_situ_publish "$out/joint$arm.json" "$opt" 1 3 6 0 5 --joint
  python -m benchmarks.compare_situ_publish "$out/blockGate$arm.json" "$opt" 1 --compact --gate-unroll 1
  flags="--joint --weights-first --gate-unroll 1"
  python -m benchmarks.compare_situ_publish "$out/gate$arm.json" "$opt" 1 $flags
  python -m benchmarks.compare_situ_publish "$out/pressure$arm.json" "$opt" 1 $flags --pressure
  export CUDA_VISIBLE_DEVICES=$((1-gpu))
  python -m benchmarks.compare_situ_publish "$out/gate$arm$CUDA_VISIBLE_DEVICES.json" "$opt" 1 $flags
done
python -m benchmarks.report_situ_publish "$out/results.csv" "$out"/{pub,compact,joint,gate,blockGate,pressure}{A,M}.json "$out"/{gateA1,gateM0}.json
for gpu in 0 1; do
  CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.compare_situ_gate_layer "$out/layer$gpu.json" 1
done
export CUDA_VISIBLE_DEVICES=0
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/trace" python -m benchmarks.profile_situ_publish adamw 3 1 5
python -m benchmarks.report_situ_mx "$out/trace.sqlite" "$out/kernels.json"
```
