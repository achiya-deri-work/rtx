# Preparing QKV and O backward operands during forward

[CuTe prototype](../../../benchmarks/eden_forward_save.py) · [Timing harness](../../../benchmarks/compare_eden_forward_save.py) · [Training harness](../../../benchmarks/train_eden_forward_save.py) · [Tests](../../../tests/test_eden_forward_save.py)

## Numerical policies

The existing experimental NVFP4 projection saves the forward row layouts. During backward it decodes those FP4 values, rotates with randomized 16-point Hadamard transforms, and quantizes again along the contraction axes of dX and dW. The new kernel reads each BF16 matrix once. Each CTA emits the usual forward rows and independently quantized columns, using a 32 × 128 transpose in 16 KiB of shared memory. Only the two column layouts and a 256-element signs buffer survive forward. Each layout still costs 9/16 bytes per original element. The row and column payloads coexist temporarily in forward.

- **Direct** uses the existing fixed outer factors of 2⁻⁷ for inputs and 2⁻¹⁰ for weights. Each orientation chooses between the 4 and 6 grids on each block of 16. It skips both backward rotations, keeps MS-EDEN gradient correction, and stochastically rounds the corrected scales. It consumes the original number of backward random draws.
- **Third** adds a peak divided by 6.75 as another scale candidate on forward rows only. This deliberately allows clipping a peak if it reduces total block error. All other choices match Direct.
- **RHT** rotates the saved columns and corresponding upstream gradients with matching signs. It samples those signs in forward. The extra RNG launch and changed random stream are part of this experiment. Native evaluation also runs the packer.
- **Six** uses just the peak divided by 6 for the saved columns. Its larger gradient error and modest timing benefit left it out of training.

The new backward prepares both dY orientations, fuses the peak calculation into that kernel, and rounds their scales on a shared grid before the two FP4 GEMMs. These measurements include the new rounding and peak schedules. They cannot attribute every microsecond to moving the pack.

## Checks

The [five-shape screen](savefixed.json) measured complete training graphs with synthetic BF16 inputs, weights and upstream gradients. Three additional changing draws per shape verified identical outputs for the unchanged 4/6 forward. An early implementation summed the candidate losses in a different order, which changed rare ties. The recorded version matches the original two eight-element reductions. At 8K D768 QKV, relative L2 errors against FP32 for output, dX and dW went from 12.30%, 15.66%, 15.66% to 12.30%, 13.02%, 13.03% with Direct. Third lowered forward error to 11.96%. These local errors do not predict held-out validation loss.

The GPU tests compare both orientations to separately packed BF16 originals, check MS-EDEN against an independent reference with and without rotation, and exercise fresh inputs, seed replay and changing stochastic draws. The focused suite passed 11 tests on SM120.

## Timing design

Torch 2.15.0+cu132 on the HOME 5090s. [GPU 0](savepair0.json) compares the existing scorecard schedules to Direct at the same GEMM settings. [GPU 1](savetune1.json) reverses the comparison order and screens four schedules for each arm before measurement. The new and previous kernels expose different schedule choices. The timing files list the choices and the selected configs. Each measurement uses four groups, ABBABAAB, BAABABBA, BAABABBA and ABBABAAB, with four seconds between groups. Each arm has 16 observations of 12 forward and backward CUDA Graph replays. The nested timing key mx denotes the indicated control, either prior NVFP4 or full MXFP8.

| GPU | Projection | F vs prior NV | B vs prior NV | F+B vs prior NV | F vs MX | B vs MX | F+B vs MX |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | 8K D768 QKV | 0.916× | 1.145× | 1.079× | 1.410× | 1.422× | 1.418× |
| 0 | 8K D768 O | 0.780× | 1.216× | 1.072× | 1.241× | 1.669× | 1.525× |
| 0 | 4K D512 QKV | 0.837× | 1.239× | 1.111× | 1.260× | 1.337× | 1.313× |
| 1 | 8K D768 QKV | 1.006× | 1.078× | 1.060× | 1.472× | 1.257× | 1.311× |
| 1 | 8K D768 O | 0.818× | 1.226× | 1.093× | 1.282× | 1.680× | 1.553× |
| 1 | 4K D512 QKV | 0.870× | 1.219× | 1.110× | 1.203× | 1.339× | 1.298× |

The joint improvement comes primarily from backward. Preparing columns in forward is expensive on small layers. Only 8K D768 QKV clears both directional speed targets for this policy. Keep separate inference and training plans. These results do not replace the original training scorecard because the backward numerical policy changed.

## Matched training

[Per-seed results](savetrain/summary.csv) · [Audit](../../../benchmarks/report_eden_forward_save.py)

The Dense32 decoder uses six D768 layers, RMSNorm, QK norm, BF16 attention and NVFP4 SiTU. Only QKV and O change. The comparison uses the training harness's original GEMM tiles throughout. Each arm saw the same 4,915,200 ordered TinyStories byte targets and 131,072 held-out targets per evaluation. We used the same initialization per seed and evaluated every 100 updates through 600. The three seeds were 711–713. All 24 runs passed the pairing and finite-metric checks. The common readout uses BF16 on the trained weights. Throughput includes the optimizer and excludes evaluation and the first 100 updates. Training arms ran sequentially with rotated order. Treat the speed estimates as indicative. Muon ran on GPU 1 and AdamW on GPU 0.

| Optimizer | Policy | Loss | Accuracy % | Common loss | k targets/s | Peak GiB |
|---|---|---:|---:|---:|---:|---:|
| muon | original | 0.93771 | 71.404 | 0.93244 | 571.7 | 1.631 |
| muon | direct | 0.93684 | 71.364 | 0.93254 | 583.0 | 1.631 |
| muon | third | 0.93683 | 71.424 | 0.93131 | 583.5 | 1.631 |
| muon | rht | 0.93725 | 71.336 | 0.93295 | 574.4 | 1.630 |
| adamw | original | 1.04335 | 68.381 | 1.04028 | 844.2 | 1.752 |
| adamw | direct | 1.04121 | 68.412 | 1.03772 | 881.7 | 1.746 |
| adamw | third | 1.04957 | 68.188 | 1.04704 | 868.9 | 1.748 |
| adamw | rht | 1.04023 | 68.422 | 1.03742 | 872.8 | 1.748 |

Direct improved native loss on two of three seeds for each optimizer. Under Muon its mean common loss was 0.00010 higher and native accuracy was 0.040 percentage points lower. Under AdamW the third scale candidate worsened mean loss by 0.00622 versus the original. Retain Direct as the lead experiment. The rotation-free comparison still uses stochastic scale rounding and MS-EDEN. Three short seeds do not establish quality equivalence or close the prior gap to MXFP8.

## Reproduction

Run each measurement on an idle SM120 card. Use a new folder and the training dataset specified in the driver.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_eden_forward_save "$out/savefixed.json" 2 0 3 1 4
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_eden_forward_save "$out/savepair0.json" 2 3 1 --pair direct
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_eden_forward_save "$out/savetune1.json" 2 3 1 --pair direct --reverse --tune
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_eden_forward_save "$out/savetrain" muon --modes original direct third rht
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_eden_forward_save "$out/savetrain" adamw --modes original direct third rht
python -m benchmarks.report_eden_forward_save "$out/savetrain"
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_eden_forward_save.py tests/test_eden_projection.py
```
