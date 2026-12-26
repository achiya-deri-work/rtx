# D512 local gradient controls

The [forward and backward study](../protocol.md) showed a persistent change from the local backward rule. This follow-up holds the output path at NVFP4 and selects input gradients (dX) and parameter gradients (dW) independently at QKV, O and SiTU. The six-block model, BF16 attention, RMS prenorm, QK RMSNorm, rotary tables, data, initialization, optimizer settings and validation cadence are unchanged.

## What is selected

The experiment uses [the split autograd operation](../../../../../benchmarks/eden_gradient_split.py) at every sublayer. It sends the same incoming gradient to both implementations, then returns exactly one gradient for each argument. For SiTU, one choice controls the gradient returned to the preceding RMSNorm. The other controls both the gate/up and down weight gradients. The internal derivative and saved tensors belong to the path computing that return value. This is a local intervention. A change to dX in a later layer changes the upstream gradients received by earlier layers. That affects their weight gradients, the global clipping factor and every subsequent update.

Here the two CSV letters identify dX and dW in that order. This differs from the forward and backward study. The forward output always uses NVFP4. Lower loss and higher accuracy are better.

| Cell | dX | dW | Trajectory |
|---|---|---|---|
| nn | NVFP4 | NVFP4 | All NVFP4 from the previous study |
| mn | MXFP8 | NVFP4 | New training run |
| nm | NVFP4 | MXFP8 | New training run |
| mm | MXFP8 | MXFP8 | NVFP4 forward with MXFP8 local gradients from the previous study |

For both reused controls, the new split graph must reproduce the first 105 updates and both validation checkpoints exactly for every seed and optimizer. The subsequent control measurements come from the [1,500-step runs](../README.md). Each mixed arm runs all 1,500 updates from initialization and consumes the NVFP4 backward random stream. The audit checks first-step loss and accuracy, the gradient norm of each policy, final RNG state, input hashes and checkpoint coverage. The GPU tests compare each returned gradient to a standalone implementation with matched local inputs, weights, incoming gradients and random draws.

Each arm sees the same 12,288,000 bytes under a paired mask schedule. The original window holds 19,712 targets and the additional window holds 157,696. Readout `native` means NVFP4, and `common` means MXFP8 for the affected layers. Both evaluators are shared across all four cells. The Δ columns subtract nn. The `dx` and `dw` columns give the changes from substituting only that gradient. `both` is the joint change and `interaction` subtracts the two individual changes from the joint change. Standard deviations use three paired seeds. Accuracy is in percent and differences are in percentage points. The two backward paths do duplicate work, so the timings of these graphs are excluded from the performance scorecard.

## Reproduce

Use the [same environment](../protocol.md) and the archived directions data. Set `out` to a new shared directory.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD" CUDA_HOME=/usr/local/cuda-13.2
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.masked_precision_gradients adamw "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.masked_precision_gradients muon "$out" &
muon=$!
wait "$adam"
wait "$muon"
python -P -m benchmarks.report_masked_precision_gradients --root "$out"
CUDA_VISIBLE_DEVICES=0 python -P -m pytest -q tests/test_masked_precision_directions.py
```

Omit `--root` to regenerate the archived CSVs. The [training code](../../../../../benchmarks/masked_precision_gradients.py) uses the original control files. The [report](../../../../../benchmarks/report_masked_precision_gradients.py) verifies them against the corresponding archive and source hashes.
