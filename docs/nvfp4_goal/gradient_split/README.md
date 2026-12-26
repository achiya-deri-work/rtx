# Which NVFP4 gradients matter for Muon?

[Completed runs](endpoints.csv) · [Matched effects](effects.csv) · [Five-model study](../matrix/README.md)

Use the same 32M dense SiTU causal decoder as the main study, on one RTX 5060 Laptop. Train for 600 steps on 4,915,200 byte targets per run with 16 sequences of length 512. Each of seeds 711, 712 and 713 gets five gradient controls and three forward cross-checks. Only compare initializations on this device. The CUDA-generated starting weights differ between the laptop and desktop even under the same seed.

| Arm | Forward | Gradient to preceding layers | Local parameter gradients |
|---|---|---|---|
| mx | MXFP8 | MXFP8 | MXFP8 |
| fixed | NVFP4 | NVFP4 | NVFP4 |
| dx | NVFP4 | BF16 reference | NVFP4 |
| dw | NVFP4 | NVFP4 | BF16 reference |
| both | NVFP4 | BF16 reference | BF16 reference |
| mx-bf | MXFP8 | BF16 reference | BF16 reference |
| mx-nv | MXFP8 | NVFP4 | NVFP4 |
| nv-mx | NVFP4 | MXFP8 | MXFP8 |

Each intervention acts on the QKV projection, the output projection and the entire dense SiTU sublayer. The attention core stays in BF16. All five NVFP4 arms execute the same forward call on the same logical inputs at initialization. A parallel BF16 calculation sees the same local input and incoming gradient. For SiTU this recomputes the gate, up and down path with BF16 products and FP32 nonlinearities. It replaces a whole local derivative, including the effects of saved activations. The experiment cannot isolate the matrix multiply from operand representation or stochastic rounding. Changing the input gradient also changes upstream parameter gradients, clipping and subsequent training state.

The split autograd function returns the native result without subtraction or addition and supplies the upstream derivative to both calculations. It selects a single gradient for each input. Eager and compiled SM120 tests compared both branches with their standalone counterparts, including outputs, input gradients and each weight gradient. The eager tests check the CUDA random state as well. The BF16 reference does extra work, so these timings are excluded from performance comparisons.

The audit requires a shared source hash, training recipe, initialization, byte stream and common BF16 readout for paired seeds. It also checks the initial native readout for every arm with the same forward precision. The factorial table uses only seeds with all five original endpoints. For each metric compute the change from replacing only dX, only dW or both, relative to native NVFP4. The interaction is the joint change minus the two individual changes. Each mean effect averages the change with the other intervention absent and present. The residual compares the joint replacement to MXFP8. These are exploratory comparisons without an equivalence claim.

## Three-seed gradient controls

All 15 runs completed and passed pairing. Each row is the mean of three seeds on one RTX 5060 Laptop. Common loss uses the same BF16 evaluation path for each set of learned weights. Lower loss is better.

| Local calculation | Native loss | Accuracy % | Common loss | Native loss recovered vs MXFP8 gap |
|---|---:|---:|---:|---:|
| Native MXFP8 | 0.91576 | 72.034 | 0.91540 | Reference |
| Native NVFP4 | 0.93811 | 71.314 | 0.93334 | 0% |
| NVFP4 with BF16 dX | 0.93297 | 71.517 | 0.92981 | 23% |
| NVFP4 with BF16 dW | 0.93437 | 71.419 | 0.92929 | 17% |
| NVFP4 with both | 0.93050 | 71.576 | 0.92592 | 34% |

Replacing both derivatives reduced native loss by 0.00515, 0.01187 and 0.00581 nats per byte and gained 0.316, 0.250 and 0.220 accuracy points. On the common readout the mean improvement was 0.00742, leaving 0.01052 of the original 0.01794 gap. The order-averaged improvements on that readout were similar for dX and dW (0.00345 and 0.00397). These data give little reason to prioritize improving only one local derivative.

## Separating forward and backward

A BF16 derivative on an NVFP4 forward still sees inputs from lower-precision preceding layers. Its remaining gap to native MXFP8 cannot by itself measure forward error. The three additional arms complete a two-by-three comparison of the two forward choices with BF16, MXFP8 and NVFP4 local derivatives. A local derivative uses its own saved operands from a parallel calculation. This is a diagnostic of the choice of local training rule, including its saved values. It does not isolate accumulator precision.

For each complete seed, change the forward and the derivatives from MXFP8 to NVFP4 in both possible orders. Average the two estimates of each effect. They sum to the full NVFP4 minus MXFP8 difference. Also compare the forwards with the same BF16 local derivative and check how the effects change at a common BF16 readout. Native readouts include the change in evaluation precision. No cross-study timing comparison is appropriate.

[All six crossed cells](endpoints.csv) · [Per-seed forward and derivative effects](forward_effects.csv)

The additional nine runs passed pairing. The following losses use the native evaluation precision for the forward. The columns indicate which local derivatives trained the model.

| Training forward | BF16 derivative | MXFP8 derivative | NVFP4 derivative |
|---|---:|---:|---:|
| MXFP8 | 0.91298 | 0.91576 | 0.92316 |
| NVFP4 | 0.93050 | 0.92913 | 0.93811 |
| NVFP4 minus MXFP8 | +0.01753 | +0.01337 | +0.01495 |

The order-averaged contributions to the native loss difference were +0.01416 from forward and +0.00820 from the derivatives. That works out to **63% forward and 37% backward** on this cohort. The forward effect was larger in every seed. The accuracy changes were −0.459 and −0.261 percentage points. With common BF16 evaluation the loss split was +0.01023 and +0.00771, or 57% and 43%. The two switch orders disagree by +0.00158 on average, with the interaction changing sign by seed. The percentages summarize this intervention on one model and optimizer. They are not universal estimates of the sources of FP4 error.

## Reproduction

Run the commands in a fresh directory using the local TinyStories byte cache. The workers share no optimizer state.

```bash
out=$(mktemp -d)
for seeds in "711" "712 713"; do
  for arm in fixed mx dw dx both; do
    python -m benchmarks.eden_gradient_split "$out" "$arm" \
      --tokens training_data/tinystories-train-00000.byte_tokens.npy --seeds $seeds
  done
done
for arm in mx-bf nv-mx mx-nv; do
  python -m benchmarks.eden_forward_cross "$out" "$arm" \
    --tokens training_data/tinystories-train-00000.byte_tokens.npy
done
python -m benchmarks.report_eden_gradient_split "$out"
```
