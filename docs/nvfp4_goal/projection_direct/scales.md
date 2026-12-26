# Can a better forward relax backward rounding?

[CuTe probe](../../../benchmarks/direct_scale_probe.py) · [Tests](../../../tests/test_direct_scale_probe.py) · [Paired GPU 0](fitspeed0.json) · [Paired GPU 1](fitspeed1.json) · [Training](fittrain/)

**Follow-up at 3,000 steps.** The [four-seed Muon study](duration/README.md) reversed the short-run ranking. The original stochastic schedule had the lowest final NVFP4 loss. Keep both experimental changes out of defaults.

## Arithmetic

Keep both gradient products concurrent. In forward, keep the E2M1 codes q selected by 4/6. On each block of 16, minimize the squared error for the fixed codes with a single scalar. Its continuous optimum is dot(x,q) / dot(q,q). Divide by the fixed outer factor, clamp to the existing positive scale range and round once to E4M3. The old scale is in that range, so exact nearest rounding cannot increase block squared error. With zero codes, every scale gives the same reconstruction. The kernel guards the denominator at 0.25, the minimum nonzero squared E2M1 value. It reuses the existing two lanes, writes the same bytes and needs no extra global pass.

Backward always packs the original BF16 columns and applies MS-EDEN to both orientations of dY. The intervention replaces stochastic rounding of **only the corrected scales** with native nearest-even E4M3 conversion. This drops the uniform generation and read in the timed kernels. It leaves the peak reduction and correction in place.

In three independent synthetic draws the QKV output relative L2 error fell from 12.308% to 12.144% with the forward fit. O went from 12.316% to 12.154%. Nearest rounding reduced dX and dW error from roughly 13.0% to 12.7–12.8%. This error metric does not measure bias over updates. Tests cover zeros, small gradients, outliers, per-block squared error and an independent reference for both gradient orientations. Compiled graph checks isolate each change with fixed upstream gradients and verify the RNG state with and without reservation.

## Speed against concurrent Direct NVFP4

[Driver](../../../benchmarks/compare_direct_scale_probe.py). Each pair uses the same tiles and BF16 inputs. All rows include packing, both gradient products and their synchronization. Each group uses the standard interleaved sequence, with four seconds between groups, 16 observations per arm and 12 replays each. GPU 1 reverses projection and experiment order. The inherited raw timing labels `mx` and `nv` denote the concurrent **NVFP4 control** and intervention here. This study is separate from the MXFP8 scorecard.

| 4K D512 | Change | GPU 0 F / B / joint | GPU 1 F / B / joint |
|---|---|---:|---:|
| QKV | Nearest | 1.010 / 1.251 / 1.174 | 1.010 / 1.182 / 1.126 |
| QKV | Fit + nearest | 0.991 / 1.253 / 1.172 | 0.997 / 1.185 / 1.122 |
| O | Nearest | 1.045 / 1.346 / 1.240 | 1.024 / 1.371 / 1.251 |
| O | Fit + nearest | 1.008 / 1.351 / 1.236 | 0.947 / 1.351 / 1.205 |

The backward change supplies the speedup. Refit alone has no demonstrated speed benefit. The lowest joint group for fit + nearest was 1.119× on QKV and 1.193× on O.

## Learning

[Factorial driver](../../../benchmarks/train_direct_scale_probe.py) · [No-draw follow-up](../../../benchmarks/train_direct_no_draws.py)

Six layers, 18.23M parameters, D512, 4,096 local tokens, NVFP4 SiTU, BF16 attention, RMSNorm and QK norm. Each 600-step run consumes 2,457,600 byte targets and evaluates on 65,536 held-out targets. Compare seeds 711–713 within each optimizer. The first four arms use the same data, initialization and schedule, reserving projection draws even for nearest rounding to control RNG consumption elsewhere. The last arm removes that reservation to test the actual faster implementation. All training uses ordinary compilation. The BF16 readout evaluates the learned parameters with common arithmetic. Compare against the fresh concurrent control within this experiment. The previous serial study has different training trajectories despite exact isolated gradient comparisons.

| Optimizer | Variant | Native loss | Accuracy | BF16 loss | Δ loss by seed | k targets/s | Peak GiB |
|---|---|---:|---:|---:|---|---:|---:|
| AdamW | Concurrent control | 1.09536 | 66.559% | 1.09209 | +0.00000 / +0.00000 / +0.00000 | 437.0 | 0.816 |
| AdamW | Fit | 1.09806 | 66.547% | 1.09480 | +0.00198 / +0.00189 / +0.00423 | 431.5 | 0.814 |
| AdamW | Nearest, reserved | 1.09984 | 66.468% | 1.09662 | +0.00140 / +0.00694 / +0.00510 | 423.9 | 0.814 |
| AdamW | Both, reserved | 1.09993 | 66.434% | 1.09730 | +0.00868 / +0.00587 / -0.00086 | 426.7 | 0.814 |
| AdamW | Both, no draws | 1.10136 | 66.367% | 1.09842 | +0.01229 / -0.00298 / +0.00869 | 431.4 | 0.816 |
| Muon + AdamW | Concurrent control | 1.01450 | 68.880% | 1.00951 | +0.00000 / +0.00000 / +0.00000 | 285.5 | 0.752 |
| Muon + AdamW | Fit | 1.01087 | 68.857% | 1.00481 | -0.00194 / -0.00334 / -0.00558 | 293.2 | 0.750 |
| Muon + AdamW | Nearest, reserved | 1.01331 | 68.913% | 1.00737 | +0.00156 / -0.00221 / -0.00291 | 295.5 | 0.750 |
| Muon + AdamW | Both, reserved | 1.01112 | 68.877% | 1.00527 | -0.00106 / -0.00368 / -0.00539 | 288.1 | 0.750 |
| Muon + AdamW | Both, no draws | 1.01124 | 68.919% | 1.00547 | +0.00216 / -0.00552 / -0.00641 | 296.8 | 0.753 |

Loss differences use native validation loss relative to the concurrent control for the same seed. Throughput is the mean of the three per-run harmonic means after step 100, excluding evaluation. Peak allocated memory is the highest recorded training value across seeds. These rates come from separate training runs and have less control over GPU clocks and host load than the paired graph timing.

Refit improved Muon loss on all three seeds with the same draws, both with and without stochastic rounding. The actual fast path retained a mean improvement of 0.00326 in native loss and 0.00404 in BF16 readout, with two seeds improving. AdamW got worse by 0.00600 and 0.00633 respectively. The common BF16 readout supports an effect on the learned weights. Three short seeds leave substantial uncertainty about longer training. The short-run results motivated the longer Muon comparison above.

## Reproduce

Run on idle SM120 GPUs in a fresh output folder. Pass `--report` to the no-draw driver on the saved directory to verify both studies without training.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_direct_scale_probe.py
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_direct_scale_probe "$out/fittrain" adamw
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_direct_scale_probe "$out/fittrain" muon
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_direct_scale_probe "$out/fitspeed0.json"
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_direct_scale_probe "$out/fitspeed1.json" --reverse
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_direct_no_draws "$out/fittrain" adamw
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_direct_no_draws "$out/fittrain" muon
```
