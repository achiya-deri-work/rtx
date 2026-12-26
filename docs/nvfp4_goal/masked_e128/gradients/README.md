# E128 attention gradient replay

[Interactive comparison](index.html) · [Optimizer stages](stages.csv) · [Sampled updates](timeline.csv) · [Head counts](spikes.csv) · [Individual blocks and seeds](seeds.csv) · [Full training gradient norms](training_norms.csv)

**O's input derivative explains the temporary V norm excess. Muon amplifies a different error in the direction of the later weight updates.** The late change is largest in block 1. A spike count would have pointed us toward block 4.

## Early V gradients

Let A = PV be the attention result and Y = A Wᵀ the output projection. O sends dA = dY W back to attention, which computes dV = Pᵀ dA. O also computes its own weight gradient dW = dYᵀ A. The two products share dY. Only the first feeds V within that backward pass.

The reference switches **O dX, O dW and V dW together** to MXFP8. Each row switches just the listed derivative on an otherwise identical NVFP4 update. We retain the NVFP4 forward in every comparison. Counts use V projection weight-gradient norms for individual heads above 1.10× the reference norm. Each optimizer has 864 observations across steps 13, 16, 24, 32, 48 and 64, four blocks, 12 heads and three seeds.

| Derivative using MXFP8 | AdamW crossings | Muon crossings | Late Muon V update difference | Late Muon O update difference |
|---|---:|---:|---:|---:|
| None | 80 | 341 | 32.13% | 30.05% |
| O input | 0 | 0 | 30.06% | 29.43% |
| O weight | 80 | 341 | 32.12% | 7.72% |
| V weight | 76 | 346 | 13.87% | 30.05% |

At update 48, 84 of 144 Muon observations crossed the threshold. The largest V ratio was 1.654× while the median pooled O gradient norm ratio was 1.003×. Across the 15 later sampled updates starting at step 96, neither optimizer had any crossings in 2,160 observations each. The absolute median V gradient norm under Muon rose from 0.149 at step 48 to 1.208 at step 192. The reference rose with it from 0.130 to 1.220. The training phase explains why a rising absolute norm can coexist with a shrinking discrepancy.

## Persistent change in direction

The table gives medians of 33 paired observations per optimizer, 11 updates from 384 through 1,500 for each seed. For each observation we pool squared norms across blocks and heads before computing relative L2 differences. The master update includes weight decay. Nesterov is reconstructed in BF16 from the clipped gradient and actual updated momentum. The two optimizers followed separate training trajectories.

| Optimizer and matrix | Raw | Clipped | First moment | Nesterov | FP32 master update | Update length ratio | Update cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muon V | 14.47% | 14.45% | 6.07% | 10.20% | 32.13% | 0.9990× | 0.9483 |
| Muon O | 12.77% | 12.82% | 4.80% | 8.25% | 30.05% | 1.0078× | 0.9552 |
| AdamW V | 10.90% | 10.90% | 5.55% | — | 5.91% | 0.9991× | 0.9983 |
| AdamW O | 12.70% | 12.70% | 5.55% | — | 5.35% | 1.0006× | 0.9986 |

For each update pair, subtracting the squared difference in lengths from the squared L2 difference gives the angular contribution. Summed across late observations, direction accounted for 99.997% of V and 99.915% of O squared Muon update differences. The [E32 solver study](../../gradient_diagnosis.md#follow-the-optimizer) traces a similar effect through the individual Newton–Schulz iterations.

| Block | Early Muon V crossings / 216 | Late Muon V update difference | Late Muon O update difference |
|---|---:|---:|---:|
| 1 | 59 | 48.26% | 40.22% |
| 2 | 65 | 31.10% | 35.92% |
| 3 | 88 | 17.88% | 23.97% |
| 4 | 129 | 15.66% | 17.19% |

The [independent full training histories](training_norms.csv) have 3,351 updates per format and optimizer in the late window. Both Muon runs clipped on every update across all seeds. The pre-clip median global norm was 2.075 with MXFP8 and 1.940 with NVFP4. AdamW clipped 48 MXFP8 and 26 NVFP4 updates. The [fixed-state norms](global_norms.csv) and stage differences show little contribution from clipping to the pooled V and O discrepancy.

**These are single-update effects.** They cannot allocate the [E128 validation gap](../README.md) to individual derivatives. In [separate E32 training](../../masked_e32/v_weight/README.md), switching O dW to MXFP8 improved all three Muon seeds while switching V dW alone raised mean loss. Keep both optimizer recipes unchanged.

## Reproduction

Using the [E128 environment and data](../protocol.md), run the following from the repository root on the original devices.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.trace_masked_e128 0 "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.trace_masked_e128 1 "$out" &
muon=$!
wait "$adam"
wait "$muon"
python -P -m benchmarks.report_e128_vo "$out" --out "$out"
python -P -m pytest -q tests/test_masked_e128_gradients.py tests/test_masked_e128_archive.py
```

The [probe](../../../../benchmarks/trace_masked_e128.py) restores parameters, FP32 masters, moments, packed expert layouts, scale history, step, data cursor and CUDA RNG before each switch. It checks the same loss and accuracy, router indices and scores, post-step RNG, range flags and valid peaks. Native updates continue the trajectory. All 9,000 training readings and six final validation scores reproduced exactly with finite state. The 126 states and 630 single-step measurements are repeated observations from six runs. The first 12 steps warm the graph and have no local switches. These diagnostic graphs run extra products and cannot estimate training speed.

[Matched O and V weight-gradient training](../weight_gradients/README.md) measures the effect over 1,500 updates.
