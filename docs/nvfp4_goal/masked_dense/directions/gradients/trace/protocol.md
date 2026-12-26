# Matched-state gradient replay

The [direction study](../../protocol.md) defines the training graphs and data. Each GPU replays three archived training histories per seed for 1,500 updates. One run uses MXFP8 throughout the four affected linears, one uses NVFP4 forward with MXFP8 backward, and one uses NVFP4 throughout. The harness requires the entire ordered history of training loss, accuracy and pre-clip norm to match each archive exactly. It checks the initialization, data and device identities.

At each sampled NVFP4 update, make two additional one-step comparisons from the state immediately before the update. Copy the full parameters, masters, moment tensors and counters into the two graph owners, and set the RNG to the NVFP4 position. At step 1 use the common initialization and fresh optimizer states. Both replays take the same masked training batch as the actual NVFP4 run. One uses MXFP8 dX and dW. The other uses NVFP4 dX and MXFP8 dW. The next snapshot replaces their states. These extra updates never enter the reference training trajectory.

## Reading the tables

| Pair | Reference | Comparison |
|---|---|---|
| backward | MXFP8 dX and dW | NVFP4 dX and dW |
| local | NVFP4 dX and MXFP8 dW | NVFP4 dX and dW |
| propagation | MXFP8 dX and dW | NVFP4 dX and MXFP8 dW |
| trajectory | Independent NVFP4 forward, MXFP8 backward training | Independent NVFP4 training |
| full | Independent MXFP8 training | Independent NVFP4 training |

The first three pairs use identical pre-update state and NVFP4 forward. The incoming training loss and accuracy must match. The mixed path and all-NVFP4 path must leave matching random streams and identical tied embedding gradients. The last SiTU down projection must return identical dW in the two MXFP8 dW paths. Each independently recomputed norm over all parameter gradients must match the trainer's recorded pre-clip norm. The comparison includes the actual global clip. Changing local weight gradients can therefore influence the clip applied to other tensors.

For each logical matrix the trace records squared L2 norms of both vectors and their difference, plus all three absolute maxima. The order per layer is eight Q heads, eight K heads, eight V heads, O, gate, up and down. Only aggregates are stored. The arrays have axes update, comparison, stage, block, matrix, statistic. The metadata gives axis labels and the sampled training histories. All six raw records are in this directory as optimizer name plus seed and the extension `.npz`.

- Relative difference is the L2 norm of comparison minus reference divided by the reference norm. The norm ratio divides the comparison norm by the reference norm. Cosine uses the three squared norms. These are disagreements between two numerical paths. Neither is an exact gradient oracle.
- The tables pool squared norms before dividing within each observation. Shares average each observation's fraction of the total squared difference. All other central values use medians. The curve gives three-seed medians at each sampled update. The role and block summaries pool all observations in each window. The windows cover step 1, steps 1–32, steps 128–256 and steps 384–1,500. The full-model norm table uses every update.
- Raw gradients are BF16. Clipping and the optimizer state use FP32. The Muon trace reconstructs the BF16 Nesterov input from the actual updated momentum buffer and clipped gradient, reruns the same batched five-step orthogonalization and verifies exact reproduction of every updated FP32 master after the shape-dependent learning rate and weight decay. Actual FP32 master deltas and BF16 visible deltas are recorded separately. AdamW uses its actual FP32 first moment and master changes.
- The independent trajectories diverge even when their norm ratios stay close to one. Use the matched-state comparisons to attribute immediate changes. The [isolated training interventions](../roles/README.md) address which changes affect learning. These runs do not test an alternative optimizer policy or measure production speed.

## Reproduce

Use the [HOME environment](../../../../masked_e128/protocol.md) with the archived schedules, source records and local training shard. Set `out` to a fresh directory.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD" CUDA_HOME=/usr/local/cuda-13.2
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.masked_gradient_trace adamw "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.masked_gradient_trace muon "$out" &
muon=$!
wait "$adam"
wait "$muon"
python -P -m benchmarks.report_masked_gradient_trace --root "$out"
```

Omit `--root` to check and rebuild the archived [heatmap](index.html). [Trace code](../../../../../../benchmarks/masked_gradient_trace.py) · [Report](../../../../../../benchmarks/report_masked_gradient_trace.py) · [Tests](../../../../../../tests/test_masked_gradient_trace.py)
