# H128 layout and scan experiments

Three changes reduced isolated preparation times on HOME RTX 5090s. None justified changing the eight-trial search or replacing a [scorecard](../coverage.csv) entry. All three are saved in a [replayable patch](experiments.patch). The working runtime still uses the [two-bank overlap](../overlap/README.md).

## Read both dY layouts directly

The standard FP32 API packs the row orientation while making a BF16 copy. It gathers that copy by expert slot for the dW transpose. The trial lets two sets of CTAs read the same source, each rounding to BF16 at the existing boundary. This drops the intermediate allocation but rereads FP32 once for each routed slot. We varied the block order and channel width. The BF16 input path already avoids the copy.

[Isolated timings](dyread0.json) use 12 samples per variant. At E32, 8192 tokens, k4 and D512, the fastest FP32 layout after a 192 MiB cache sweep took 36.86 µs against 42.99 µs. With warm inputs the original led at 21.73 µs. These results use synthetic balanced permutations. The compiled test uses the original fixed assignments and selects the trial by two preliminary screens.

| Tokens / E | dY | Layout | B vs prior NV | F+B vs prior NV | F vs MX | B vs MX |
|---|---|---|---:|---:|---:|---:|
| 4096 / 32 | FP32 | serial32 | 1.0147 | 0.9991 | 1.0730 | 1.0152 |
| 8192 / 32 | FP32 | mix64 | 1.0033 | 1.0014 | 1.2202 | 1.2067 |
| 8192 / 128 | FP32 | stripe32 | 1.0132 | 1.0081 | 1.0632 | 1.9552 |
| 4096 / 32 | BF16 | serial32 | 1.0103 | 1.0092 | 1.0808 | 1.1230 |
| 8192 / 32 | BF16 | mix32 | 0.9888 | 0.9924 | 1.2057 | 1.4132 |

[FP32 boundary on GPU 0](dyf0.json) and [BF16 boundary on GPU 1](dybf1.json) are separate experiments. BF16 exposes casts to Inductor on the NV arm and rounds the output on both arms. Use the FP32 comparison for historical continuity. [Peak allocations](dydirectmem0.json) on GPU 0 with serial32 were unchanged for every tested shape. The incremental backward peaks were 51.19, 95.00 and 145.13 MiB respectively, measured with live forward outputs and gradients. Eliminating that temporary did not lower the high-water mark.

## Pack the second bank alongside input scatter

The trial scans down first, then combines the final gate/up pack with the token scatter in one grid. Both use independent CTAs. [Isolated preparation](jointspread0.json) for E36 fell from 34.93 to 32.85 µs. Full-layer forward did not reproduce that gain.

| Tokens / E | GPU 0 F vs prior NV | GPU 1 F vs prior NV | GPU 0 F+B vs prior NV | GPU 1 F+B vs prior NV |
|---|---:|---:|---:|---:|
| 4096 / 32 | 1.0057 | 1.0411 | 1.0010 | 1.0162 |
| 8192 / 32 | 0.9947 | 0.9971 | 0.9911 | 0.9930 |
| 7680 / 36 | 1.0004 | 0.9996 | 1.0013 | 1.0027 |

[GPU 0](jscheck0.json) · [GPU 1](jscheck1.json) · [Nsight Systems medians](jointtrace.json) · [Plans](jointtrace_configs.json)

The 12-replay E36 trace gives 124.99 → 124.64 µs forward. The first scan shrank from 9.3 to 5.0 µs. The next mixed pass rose from 14.5 to 17.5 µs and the last grid took 19.6 µs against 18.0 µs for two separate kernels. E32 at 4K is the only promising forward case. Its absolute ratio to full MXFP8 is still 1.11–1.13×. At 8K the joint trial lost on both boards.

## Packed magnitude comparisons

The [scan sweep](packscan0.json) compares two unsigned BF16 magnitudes at once with max.u16x2, and varies load width, chunk size and bank order. The best of eight combinations took 34.72 µs against 34.93 at E36. At E128 the best took 95.29 µs against 95.20. E64 reached 53.36 against 55.66 with a different first bank. These are preparation-only screens. The change in bank order confounds attributing that gain to the instruction.

## Reproduction

Use a scratch copy of the checkout with the same environment as the overlap study. Apply the patch there. It contains the experimental kernels, entry points and tests. The patch was replayed and checked byte for byte. The direct gradient run passed 67 regression tests before the forward changes. Both full-layer probes check output, all four gradients and RNG state against the previous schedule for three changed inputs. They time four groups in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps, 16 samples per arm and 12 graph replays per sample. Ratios use the inverse median of candidate time divided by control time across groups. MX denotes the complete saved MXFP8 path.

```bash
git apply docs/nvfp4_goal/layout_trials/experiments.patch
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_dual_dy "$out/dyread0.json" 0 5 3
python -m benchmarks.compare_situ_dual_dy "$out/dyf0.json" 0 5 3
python -m benchmarks.profile_situ_gradient_memory "$out/dydirectmem0.json" 5 0 3 --dual serial32
python -m benchmarks.probe_situ_joint_scatter "$out/jointspread0.json" 1 5 0 6 3
python -m benchmarks.probe_situ_joint_scatter "$out/packscan0.json" 5 1 0 6 3 --packed
python -m benchmarks.compare_situ_joint_scatter "$out/jscheck0.json" 1 5 0 --lock down_mix
nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/jointtrace" python -m benchmarks.profile_situ_h128 "$out/jointtrace_configs.json" 1 0 5 --joint
python -m benchmarks.report_situ_mx "$out/jointtrace.sqlite" "$out/jointtrace.json"
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.compare_situ_dual_dy "$out/dybf1.json" 5 0 --bf16
python -m benchmarks.compare_situ_joint_scatter "$out/jscheck1.json" 1 0 5 --lock down_mix
python -m pytest -q tests/test_situ_{dual_dy,scatter_dy,overlap,partner_tile,register_gate}.py tests/test_mxfp8_situ.py
```
