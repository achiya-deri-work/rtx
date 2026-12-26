# E32 SiTU experts with direct weight gradients

[CuTe kernels](../../../benchmarks/situ_down_save.py) · [Whole-layer benchmark](../../../benchmarks/compare_situ_down_save.py) · [Numerical tests](../../../tests/test_situ_down_save.py) · [Rebuild tables](../../../benchmarks/report_situ_down_save.py)

**Combining down-gradient preparation with the forward reduction made the full routed layer 2.7–5.0% faster** when paired with direct gate/up gradients and a third input scale. All 16 paired groups beat [the previous one-pass NVFP4 policy](../one_pass/README.md). Forward alone slowed down. At 8K it still cleared 1.35× MXFP8 on both GPUs. At 4K the original forward is preferable for inference. The public defaults and dynamic speed scorecard remain unchanged.

## Where preparation belongs

The layer has 32 experts, D512, H128, top four and RMS-normalized input. Forward uses BF16 token rows and weights. The two projections run in NVFP4 with a quantized SiTU intermediate. The previous one-pass kernel already saved the transposed weights. Its backward decoded each FP4 activation, applied a signed 16-point Hadamard transform and requantized for the two weight gradients.

- **Down dW** now uses the saved BF16 gate/up pair from the first projection. During forward, one set of CTAs computes the FP32 weighted output. Interleaved CTAs read the preactivations in their existing 8×8 layout, recompute SiTU in FP32, multiply by the route weight, and transpose a 64×64 tile in shared memory. The kernel saves an FP4 column layout with one E4M3 code per 16 slots, an outer scale of 1/16 and a peak/6 fit. This costs 2.25 MiB per 8K layer. Aligning a separate pack with the output through one custom op also prevents AOTAutograd from moving it back into backward.
- **Gate/up dW** retains the original BF16 X instead of replicated FP4 rows. At 8K this is 8 MiB plus 32 KiB of unit equalizers versus 9 MiB of FP4 payload and scales. The physical change depends on other consumers retaining X. Transposition and quantization share the backward gradient scale rounding launch. Both dW products drop their rotations. The unrotated dY pack keeps MS-EDEN and stochastic rounding. The layer consumes the original number of random draws. Unit equalization also allows dX to use an ordinary product.
- **Input fit** tests peak/6.75 alongside peak/4 and peak/6 on each 16-channel group. The third candidate permits clipping a large entry when it lowers the group's summed squared error. The weight grids stay unchanged.

[Initial screen](ds0c.json) varies one choice at a time. At 8K, separate forward packing with peak/6 took 212.5 µs combined. Delaying that pack to backward took 213.5 µs. Sharing the forward reduction took 211.4 µs. Adding the direct gate/up gradient reduced this to 205.4 µs. The third grid measured 203.6 µs. These are exploratory medians. The small differences between adjacent options need independent confirmation. Only the complete recipe went through the paired timing protocol.

## Controlled measurements

[GPU 0](dspair0.json) · [GPU 1](dspair1.json) · [Median, p95, p99 and weakest group](timings.csv)

Both HOME RTX 5090s used Torch 2.15.0+cu132, CuTe DSL 4.9 and fullgraph compilation. Each layer includes weight and input preparation, both projections, FP32 combine, FP32 incoming gradient and all four gradients. Balanced assignments are fixed and shuffled. The MX control is MXFP8 forward and backward. The two controls use their previous schedules. Each pair used ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Each arm has 16 observations of 12 CUDA Graph replays. GPU 1 reversed capture and comparison order. Speedups are the reciprocal median of within-group candidate/control ratios. F+B is measured jointly.

| Tokens | GPU | F vs prior NV | B vs prior NV | F+B vs prior NV | F vs MX | B vs MX | F+B vs MX |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 0.909 | 1.091 | 1.027 | 1.275 | 1.118 | 1.173 |
| 4096 | 1 | 0.940 | 1.114 | 1.050 | 1.277 | 1.150 | 1.198 |
| 8192 | 0 | 0.976 | 1.070 | 1.042 | 1.399 | 1.303 | 1.335 |
| 8192 | 1 | 0.966 | 1.068 | 1.035 | 1.402 | 1.327 | 1.351 |

## Arithmetic checks

These are median relative L2 errors against the full FP32 layer over three changing synthetic draws at 8K. The second row isolates the new backward under the original forward arithmetic. Moving the same weighted pack between phases produced identical dW. Output, dX and route gradients matched exactly until changing the input grid. The harness also checks generator state after each graph replay.

| Policy | Output | dX | Gate/up dW | Down dW | Route gradient |
|---|---:|---:|---:|---:|---:|
| Previous NV | 24.43% | 25.22% | 26.18% | 25.46% | 26.21% |
| Both direct | 24.43% | 25.22% | 24.43% | 23.86% | 26.21% |
| Both direct and third grid | 24.18% | 25.08% | 24.29% | 23.59% | 26.05% |
| MXFP8 | 6.57% | 6.62% | 6.63% | 6.58% | 6.61% |

## Matched training

[Runner](../../../benchmarks/train_situ_down_save.py) · [Per-seed results](training.csv) · [New runs](train/) · [Earlier matched controls](../one_pass/train/fused/)

The 49M causal decoder uses six D512 layers, RMSNorm, QK norm, MXFP8 QKV and O, BF16 attention, NVFP4 shared experts and live balanced routing. Each optimizer used the same board as its control and the same three initializations, 600 updates, 4,915,200 training targets and 131,072 disjoint TinyStories validation targets. The control is the previous normalized one-pass kernel. Both new arms pack the down operand during combine and use direct gate/up dW. Only the third-grid arm changes the forward values. In the JSON, use routed_policy for the intervention. The inherited expert metadata describes the parent schedule.

The harness verifies initialization, data hashes, optimizer settings, the common step-zero readout, and complete finite trajectories. The direct arm also matches the previous initial native readout exactly. A check initially rejected an omitted wide_down field because the schedule materialized its default value of false. We fixed the comparison and restarted both workers. The excluded seed 711 [AdamW](repeats/adamw.json) and [Muon](repeats/muon.json) runs have identical metadata to the repeats except for the runner hash. Their initial metrics matched exactly. Final native losses differed from the repeats by 0.00500 and 0.00032 respectively. This single repeat gives limited evidence about run-to-run variation.

Common loss evaluates the learned parameters with BF16 substituted for the low-precision operations. Throughput averages the five 100-update intervals after warmup and includes the optimizer. The runs are sequential and use ordinary compiled training. The interleaved layer measurement gives stronger timing evidence.

| Optimizer | Policy | Native loss | Accuracy % | Common loss | Peak GiB | k targets/s |
|---|---|---:|---:|---:|---:|---:|
| AdamW | Prior | 1.00566 | 69.451 | 1.00380 | 2.095 | 539.4 |
| AdamW | Both direct | 1.00620 | 69.341 | 1.00483 | 2.101 | 538.0 |
| AdamW | Both direct and third grid | 1.00475 | 69.401 | 1.00341 | 2.104 | 542.4 |
| Muon | Prior | 0.92780 | 71.616 | 0.92448 | 1.908 | 374.9 |
| Muon | Both direct | 0.93017 | 71.523 | 0.92769 | 1.914 | 388.3 |
| Muon | Both direct and third grid | 0.92956 | 71.537 | 0.92587 | 1.917 | 383.4 |

Averaging three seeds, the extra input candidate recovered some of the loss gap under both optimizers. Muon still gave higher validation loss than the original on every seed (+0.00071, +0.00076, +0.00380). The full candidate had lower accuracy on all six pairs. Keep this as a training experiment. The numerical improvements on synthetic gradients do not establish equivalent learning or justify removing stochastic rounding.

## Trace and next bottleneck

The [original trace](experttrace0.json) and [direct trace](experttrace_third.json) each cover 12 replays per direction on GPU 0. The fourth forward kernel now combines routes and saves weighted Z. At 8K this took 12.38 µs versus 8.56 µs for combine alone. The backward partner pack for down dW was replaced by a scale-only kernel taking 5.54 µs versus 9.10 µs. The gate/up partner pack fell from 17.97 to 16.08 µs. The two unit-equalizer pointwise launches disappeared. Trace spans include profiling overhead and can move with clocks and cache state.

At 8K the remaining largest individual backward costs are FP32 dY scatter (19.95 µs), the paired SiTU derivative (19.49 µs) and the gate/up partner pack (16.08 µs). The same-card MXFP8 medians imply about 2–5 µs of additional savings to cross 1.35× backward at 8K. At 4K the shortfall is about 11–13 µs backward and 2–3 µs forward. Keep the forward-only path free of training saves.

## Reproduction

Run each command on an idle SM120 board from the repository root. The training script checks the recorded control board identity. The matching token file and local controls must be available. Profile the two policies separately.

```bash
out=$(mktemp -d)
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_down_save "$out/ds0c.json" 0 5
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_down_save "$out/dspair0.json" 0 5 --confirm third
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_down_save "$out/dspair1.json" 5 0 --reverse --confirm third
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_down_save "$out/train" adamw
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_down_save "$out/train" muon
python -m benchmarks.report_situ_down_save "$out" --training
for tag in mixed_stream third; do
    CUDA_VISIBLE_DEVICES=0 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/$tag" python -m benchmarks.profile_situ_normalized 0 5 --tag "$tag"
    python -m benchmarks.report_situ_mx "$out/$tag.sqlite" "$out/$tag.json"
done
python -m pytest -q tests/test_situ_down_save.py tests/test_situ_one_pass.py tests/test_one_pass_report.py tests/test_situ_square_input.py tests/test_situ_forward_save.py tests/test_situ_down_report.py
```
