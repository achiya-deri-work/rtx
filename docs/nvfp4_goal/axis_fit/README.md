# E32 forward weight fitting and backward scale rounding

The [previous H128 schedule](../axis_tiles/README.md) prepares the weight transpose and the route-weighted SiTU operand for dW during forward. It retains BF16 X and packs X for dW alongside the backward scale conversion. We keep this split, the corrected FP32 gate epilogue, MS-EDEN, the third X candidate and unit equalization for normalized inputs. This study changes the two 16×16 weight grids used in **both** orientations and the rounding of the E4M3 gradient scales in **both** routed projections. The shared expert remains unchanged.

## What happened to the model speedup

[Full-step harness](../../../benchmarks/profile_situ_axis_step.py) · [Timing distributions and phase medians](steps.csv)

The 49M run used six D512 layers, E32 top four, H128, a shared H512 branch, MXFP8 projections, BF16 attention, 16 × 512 targets per step and seed 711. The original direct policy (`third`) materializes random uniforms. The corrected policy generates them on demand with one independent seed per layer. The grouped version asks Torch 2.15 Inductor for one seed in the same batch as the shared branch. This uses a private compiler primitive in the benchmark.

| Optimizer | Pair | Compiled ms, original → new | Replay ms, original → new | Same final state as original |
|---|---|---:|---:|---|
| AdamW | Corrected | 16.201 → 16.193 | 15.721 → 15.664 | No |
| AdamW | Grouped | 16.207 → 16.063 | 15.706 → 15.660 | Yes |
| Muon | Corrected | 21.671 → 21.670 | 21.010 → 20.929 | No |
| Muon | Grouped | 21.518 → 21.691 | 20.992 → 20.947 | Yes |

The separate seed draws changed the full-model random stream. Grouping restored exact tensor equality for the model, FP32 masters, optimizer buffers and CUDA generator after 13 and 141 updates under both optimizers. Within each policy, compiled execution and replay also agreed, including after the separately instrumented phase samples. No new graphs compiled during timing. These checks use deterministic Torch execution and fixed-rate optimizers.

The 1–2% slowdown in the earlier sequential runs did not recur consistently in this interleaved test. Replay improved by 0.2–0.4% relative to the replayed controls. Saving about 6 µs of backward per layer would remove just 36 µs from a 16–21 ms step. These samples cannot establish such a small benefit reliably. The larger 2–4% effect comes from replaying the whole update. Each policy has 16 observations of eight consecutive updates per mode. The A/B order alternates ordinary execution and replay and rotates the order of policies. The CSV includes coarse p95 and p99 values and independent phase measurements.

## Where precision improves

[CuTe changes](../../../benchmarks/situ_axis_fit.py) · [Screen and paired benchmark](../../../benchmarks/compare_situ_axis_fit.py) · [Full numerical screen](screen.csv)

The baseline tries peak/4 and peak/6. The selected alternative tries peak/6 and peak/6.75, allowing clipping when it lowers squared error over 256 coefficients. All fits use a fixed outer factor of 1/1024 and round the local factor to E4M3 before scoring it. The two orientations reuse one payload and one scale per square. The gradient experiment replaces stochastic scale rounding with hardware round-to-nearest, retaining the MS-EDEN scale correction.

Mean relative L2 error in percent versus FP32 for three 8K draws. Truncated weights use σ = 0.02 with two-sigma truncation and a down scale of 1/√12. The Gaussian cases use σ = 0.02 for both banks. Assignments are fixed and balanced. The [4K results](axfit1.json) show a similar pattern.

| Weights | Divisors | Rounding | Output | dX | dGate/up | dDown | dRoute |
|---|---|---|---:|---:|---:|---:|---:|
| Truncated | 4, 6 | Stochastic | 23.76 | 24.72 | 24.04 | 23.31 | 25.47 |
| Truncated | 4, 6 | Nearest | 23.76 | 24.41 | 23.73 | 23.16 | 25.32 |
| Truncated | 6, 6.75 | Stochastic | 23.23 | 24.05 | 23.56 | 22.94 | 24.94 |
| Truncated | 6, 6.75 | Nearest | 23.23 | 23.76 | 23.26 | 22.78 | 24.83 |
| Gaussian | 4, 6 | Stochastic | 24.18 | 25.07 | 24.28 | 23.61 | 26.17 |
| Gaussian | 4, 6 | Nearest | 24.18 | 24.77 | 23.99 | 23.46 | 26.01 |
| Gaussian | 6, 6.75 | Stochastic | 23.72 | 24.53 | 23.89 | 23.26 | 25.68 |
| Gaussian | 6, 6.75 | Nearest | 23.72 | 24.25 | 23.59 | 23.11 | 25.53 |

The 4.375 and 6.75 pair lowered truncated output error further to 22.95%, but Gaussian error was 24.01%. Adding 6 as a third candidate reached 22.92% and 23.72%. We carried the two-candidate 6 and 6.75 pair into training for its consistent improvement across both distributions at unchanged candidate count. Single-draw error does not measure accumulated bias.

## Training

[Runner](../../../benchmarks/train_situ_axis_fit.py) · [Individual results](train/training.csv) · [Validation histories](train/)

Each of the four policies starts from identical weights and sees the same 4,915,200 TinyStories targets per seed. Validation covers 131,072 disjoint targets. Each run uses 600 updates with the same 49M model as the dispatch study. AdamW runs on GPU 0. Muon with AdamW on the remaining parameters runs on GPU 1. Seeds 711–713 each use the same data. The runner checks the initialization, common BF16 readout, optimizer, schedule, device identity, token hashes and final generator state. It also checks that changing backward rounding leaves the initial forward metrics unchanged. The nearest runs reserve a seed for each routed layer without generating the individual uniforms, so the shared expert gets the same random stream. The layer timing omits that reservation for nearest.

Rates include the complete compiled update, omit the first 100 steps and exclude evaluation. These sequential training rates are descriptive. They have less power to resolve small changes than the paired layer timings. Common loss evaluates the learned parameters in BF16. The JSON field `routed_policy` identifies the kernel override. The expert schedule records the parent configuration.

| Optimizer | Weights | Gradient scales | Loss | Accuracy % | Common loss | k targets/s | Peak MiB |
|---|---|---|---:|---:|---:|---:|---:|
| AdamW | 4, 6 | Stochastic | 1.00506 | 69.460 | 1.00365 | 514.1 | 2144 |
| AdamW | 4, 6 | Nearest | 1.00404 | 69.407 | 1.00257 | 515.7 | 2146 |
| AdamW | 6, 6.75 | Stochastic | 1.00552 | 69.330 | 1.00397 | 514.6 | 2148 |
| AdamW | 6, 6.75 | Nearest | 1.00563 | 69.407 | 1.00428 | 515.4 | 2148 |
| Muon | 4, 6 | Stochastic | 0.92904 | 71.590 | 0.92569 | 375.9 | 1954 |
| Muon | 4, 6 | Nearest | 0.92940 | 71.574 | 0.92616 | 369.8 | 1954 |
| Muon | 6, 6.75 | Stochastic | 0.92933 | 71.562 | 0.92579 | 369.0 | 1950 |
| Muon | 6, 6.75 | Nearest | 0.92786 | 71.577 | 0.92506 | 376.1 | 1952 |

Compared with 4/6 stochastic, 6/6.75 nearest changed loss by −0.00627, +0.00083 and +0.00715 on AdamW, and +0.00079, −0.00084 and −0.00349 on Muon. Mean accuracy moved by −0.052 and −0.013 percentage points. The more accurate weight fit did not consistently improve training, and the original fit also tolerated nearest rounding in this short test. Three seeds with the same corpus window cannot establish equivalence, a causal interaction between the two changes, or long-run stability. MS-EDEN remains active in all arms.

## Paired layer timings

Each comparison includes packing from BF16, both NVFP4 forward products, route combine and saving the backward operands, both input gradients and both weight gradients, and route gradients. The MXFP8 control uses MXFP8 in both directions. Each arm gets 16 samples of 12 forward and backward CUDA Graph replays, in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps. GPU 1 reverses capture, shape and baseline order. The timing draw uses Gaussian weights and seed 733. The normalized E32 test has no router or optimizer. [Median, p95, p99 and weakest timing group](timings.csv).

| Tokens | GPU | Divisors | F vs MX | B vs MX | F+B vs MX | Weakest F vs MX | Weakest B vs MX | F+B vs 4/6 stochastic |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 8192 | 0 | 4, 6 | 1.3826 | 1.5015 | 1.4610 | 1.3469 | 1.4862 | 1.0483 |
| 8192 | 0 | 6, 6.75 | 1.3810 | 1.5023 | 1.4600 | 1.3451 | 1.4910 | 1.0456 |
| 8192 | 1 | 4, 6 | 1.3782 | 1.4912 | 1.4523 | 1.3482 | 1.4686 | 1.0229 |
| 8192 | 1 | 6, 6.75 | 1.3789 | 1.4877 | 1.4510 | 1.3504 | 1.4754 | 1.0241 |
| 4096 | 0 | 4, 6 | 1.2708 | 1.3085 | 1.2937 | 1.2666 | 1.3072 | 1.0414 |
| 4096 | 0 | 6, 6.75 | 1.2721 | 1.3102 | 1.2956 | 1.2680 | 1.3080 | 1.0412 |
| 4096 | 1 | 4, 6 | 1.2882 | 1.3250 | 1.3103 | 1.2608 | 1.3228 | 1.0674 |
| 4096 | 1 | 6, 6.75 | 1.2858 | 1.3279 | 1.3125 | 1.2833 | 1.3188 | 1.0718 |

Nearest improves 8K joint layer throughput by 2.3–4.8% over corrected stochastic rounding. It gives 1.45–1.46× against full MXFP8. The weakest forward group missed 1.35× for each recipe on at least one board, so neither qualifies under the all-groups rule. The 4K case still needs roughly 5–6% more forward throughput and 2–3% more backward throughput on median. Keep these candidates experimental. The 4/6 fit retains the original forward policy at essentially the same speed. The 6/6.75 fit improves synthetic numerics and had the best mean Muon loss. Neither has a demonstrated training throughput advantage across optimizers.

## Reproduction

Torch 2.15.0+cu132 and CuTe DSL 4.9 on two HOME RTX 5090s. Use the same local TinyStories file and board identities for training. The kernel substitutions are scoped to the benchmark process. Run these commands from the repository root. The captured data omit setup costs.

```bash
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
for gpu in 0 1; do
    export CUDA_VISIBLE_DEVICES=$gpu
    opt=adamw
    index=0
    flags=()
    if ((gpu)); then opt=muon; index=5; flags=(--reverse); fi
    for mode in corrected grouped; do
        python -m benchmarks.profile_situ_axis_step "$out/axstep$gpu$mode.json" "$opt" "$mode" "${flags[@]}"
    done
    python -m benchmarks.compare_situ_axis_fit "$out/axfit$gpu.json" "$index" "${flags[@]}"
    python -m benchmarks.train_situ_axis_fit "$out/train" "$opt" tail
    for bank in tail base; do
        for idx in "$index" "$((5-index))"; do
            python -m benchmarks.compare_situ_axis_fit "$out/ax${bank}${gpu}_$idx.json" "$idx" --selected "${bank}_rn" "${flags[@]}"
        done
    done
done
python -m benchmarks.train_situ_axis_fit "$out/train" report tail
python -m benchmarks.report_situ_axis_fit "$out"
python -m pytest -q tests/test_situ_axis_fit.py tests/test_situ_axis_fit_report.py
```

[Kernel checks](../../../tests/test_situ_axis_fit.py) verify each weight fit against the best independently quantized grid, exact transpose agreement, all nonnegative finite E4M3 codes, ties and saturation. [Result checks](../../../tests/test_situ_axis_fit_report.py) rebuild the CSV files and reject incomplete or reordered measurements.
