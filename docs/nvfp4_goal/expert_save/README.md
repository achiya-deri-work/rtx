# H128 gate and up gradient preparation

[CuTe study](../../../benchmarks/situ_forward_save.py) · [Timing](../../../benchmarks/compare_situ_forward_save.py) · [Training](../../../benchmarks/train_situ_forward_save.py) · [Tests](../../../tests/test_situ_forward_save.py)

The original NVFP4 path scatters quantized X into each assigned expert during forward. It saves those FP4 rows, decodes and rotates them in backward and requantizes along each expert’s token axis to form dW. The study quantizes the original equalized BF16 X independently along that axis, inside 64 × 64 tiles. It drops the corresponding randomized Hadamard transform on both sides of gate/up dW. MS-EDEN, stochastic scale rounding and the other backward products stay in place. The original and new graphs consume the same number of random draws.

The [screen](gatefast0.json) compares two ways to prepare the columns in forward and two ways to do it later. Each option uses either the 4/6 fit or just the peak divided by 6 for the columns. Forward rows always use 4/6. All versions with a given fit produced identical gate/up gradients across three changing draws per shape. Output, input gradient, down gradient and router gradient matched the previous implementation bit for bit. Across the three draws at E36, mean relative L2 error for the gate/up gradient versus FP32 went from 26.29% to 24.53% with the cheaper single fit. The standalone accuracy check uses synthetic inputs.

- In forward, `both` gathers once per expert slot and writes both orientations. `mixed` retains the original token scatter and adds column CTAs on the same grid as scatter and the second weight pack.
- In backward, `late` gathers and packs separately. `joined` runs these CTAs on the same grid as final gradient scale rounding. Both keep the original BF16 X and its per-token FP32 equalizer. This avoids retaining a separate quantized X per route.
- The suffix `6` selects the cheaper column fit.

## Whole routed layer time

[GPU 0](gateconfirm0.json) · [GPU 1, reversed](gateconfirm1.json)

Both HOME RTX 5090s used Torch 2.15.0+cu132. Each row includes both forward projections, FP32 combine and all gradients. The inputs are BF16 with fixed balanced assignments. Routing decisions and shared experts are outside the timing. Controls use the existing H128 schedules with dynamic outer factors and full MXFP8 or the prior NVFP4 path. There is no new tuning. Four groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Each arm has 16 observations of 12 graph replays. Within each timing record the key mx denotes the indicated control. Ratios divide control time by candidate time.

| GPU | E / k / D / tokens | Path | F vs NV | B vs NV | F+B vs NV | F vs MX | B vs MX | F+B vs MX |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 0 | 32 / 4 / 512 / 8192 | mixed6 | 0.838× | 1.095× | 0.995× | 1.059× | 1.335× | 1.227× |
| 0 | 32 / 4 / 512 / 8192 | joined6 | 0.999× | 1.009× | 1.006× | 1.259× | 1.228× | 1.238× |
| 0 | 36 / 6 / 768 / 7680 | mixed6 | 0.795× | 1.170× | 1.015× | 1.111× | 1.967× | 1.615× |
| 0 | 36 / 6 / 768 / 7680 | joined6 | 0.986× | 1.052× | 1.030× | 1.374× | 1.765× | 1.632× |
| 1 | 36 / 6 / 768 / 7680 | joined6 | 0.989× | 1.049× | 1.028× | 1.387× | 1.831× | 1.681× |
| 1 | 32 / 4 / 512 / 8192 | joined6 | 0.998× | 1.005× | 1.004× | 1.261× | 1.256× | 1.257× |
| 1 | 64 / 8 / 1024 / 4096 | joined6 | 1.001× | 1.045× | 1.029× | 1.258× | 1.964× | 1.690× |

Moving work into forward sped up E36 backward by 17%, leaving only 1.5% combined. The joined backward version gained 2.8–3.0% combined on E36. It also kept both directions above 1.35× against full MXFP8 there. E32 still misses both targets. E64 misses forward. The 30-workload scorecard excludes these changed numerical policies.

## Memory

[Allocation measurements and grid screen](grid1.json) · [Harness](../../../benchmarks/situ_weight_grids.py)

The compiled layer measurement excludes resident arguments and includes the FP32 result and newly allocated gradients. The joined path keeps the input alive, so these incremental measurements overstate the end-to-end saving if the rest of a model could otherwise free X. At k routes per token, the saved input changes from 9k/16 bytes per channel to a reference to 2 bytes per channel plus one FP32 factor per token. Other saved tensors remain.

| Experts | After forward MiB, prior → joined | Peak MiB, prior → joined |
|---|---:|---:|
| 32 | 46.88 → 37.91 | 95.00 → 87.03 |
| 36 | 73.20 → 54.24 | 151.58 → 132.37 |
| 64 | 66.00 → 48.02 | 144.38 → 141.75 |

## Changing the forward weight fit

Each weight warp still evaluates two scales per 16 × 16 square, sharing the winner between the two orientations. We replace divisors 6 and 4 with 6 and 6.75 (clip), or 4.25 and 6.75 (shift). Each alternative can clip a peak to reduce total squared error. Input and activation grids are unchanged. Both variants use the joined gate/up gradient path. The table shows whole-layer output relative L2 error versus FP32 on E36. The tail stress multiplies one weight per 32 × 16 by five.

| Weight draw | Original | Clip | Shift |
|---|---:|---:|---:|
| Normal | 24.38% | 23.88% | 24.18% |
| Normal truncated at two standard deviations | 24.08% | 23.41% | 23.16% |
| Uniform | 23.28% | 22.80% | 21.66% |
| Normal with outliers | 25.62% | 25.99% | 26.41% |

Clip gave the smaller outlier regression and the better fit on normal draws. We carried that arm to matched training. These initial times come from a screen, so small timing differences are inconclusive.

## MoE82 training

[Results by seed](gatetrain/summary.csv) · [Audit](../../../benchmarks/report_situ_forward_save.py) · [Weight intervention](../../../benchmarks/train_situ_weight_grids.py)

Six D768 layers, 32 H128 experts, top four and one H768 shared expert. Both sides use NVFP4 SiTU and QKV/O projections with BF16 attention. The routed kernel uses the D768 schedule throughout. Each run consumes the same 4,915,200 TinyStories training byte targets in 600 updates with validation every 100. The harness checks initialization and the common BF16 readout per seed, data hashes, schedules, optimizer settings and finite metrics. Muon with AdamW ran on GPU 1 and AdamW on GPU 0. Original and joined rotated order across seeds 711–713. Clip ran separately afterward. Mean rates include optimizer steps 101–600 and exclude validation. Small rate differences are inconclusive.

| Optimizer | Path | Native loss | Accuracy % | BF16 readout loss | k targets/s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|
| muon | original | 0.92159 | 71.803 | 0.91747 | 314.1 | 2.638 |
| muon | joined6 | 0.92274 | 71.732 | 0.91837 | 314.5 | 2.635 |
| muon | clip | 0.92308 | 71.706 | 0.91910 | 314.3 | 2.632 |
| adamw | original | 1.01486 | 69.138 | 1.01313 | 434.5 | 2.941 |
| adamw | joined6 | 1.01500 | 69.192 | 1.01294 | 434.1 | 2.938 |
| adamw | clip | 1.01436 | 69.120 | 1.01187 | 435.5 | 2.935 |

The [paired E36 timing](gridpair1.json) measured 1.034× combined for Clip against the prior NVFP4 layer and only 1.005× against joined6. The same arithmetic change produced little benefit in the model. Mean native loss under Muon increased by 0.00149 against the original. AdamW decreased by 0.00049. Three short seeds cannot establish equivalence. Keep the original scale policy. The direct gradient option remains experimental for shapes with a repeatable gain. Removing more backward corrections would need separate matched evidence.

## Reproduction

The focused SM120 suite passed 25 tests, including independent scale fits, transposed layouts, gradient isolation, RNG replay and earlier projection and derivative paths.

Use fresh output paths, the indicated training data and one job per GPU. The grid harness temporarily substitutes the weight packer inside its process. Run it in isolation.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_forward_save "$out/gatefast0.json" 0 1 6
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_forward_save "$out/gateconfirm0.json" 0 1 --pair mixed6 joined6
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_forward_save "$out/gateconfirm1.json" 1 0 6 --pair joined6 --reverse
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.situ_weight_grids "$out/grid1.json" 1 0 6
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.situ_weight_grids "$out/gridpair1.json" 1 --pair clip
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_forward_save "$out/gatetrain" muon
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_forward_save "$out/gatetrain" adamw
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_weight_grids "$out/gatetrain" muon
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_weight_grids "$out/gatetrain" adamw
python -m benchmarks.report_situ_forward_save "$out/gatetrain" --grids
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_forward_save.py tests/test_situ_overlap.py::test_paired_fma_scope tests/test_situ_overlap.py::test_corrected_derivative_bytes tests/test_situ_experts.py::test_paired_matches_split tests/test_eden_forward_save.py tests/test_eden_projection.py --tb=short
```
