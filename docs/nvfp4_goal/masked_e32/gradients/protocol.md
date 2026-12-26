# E32 backward precision study

[Switch implementation](../../../../benchmarks/masked_e32_gradients.py) · [Replay](../../../../benchmarks/trace_masked_e32_gradients.py) · [Learning runs](../../../../benchmarks/learn_masked_e32_gradients.py) · [Next-batch probe](../../../../benchmarks/route_masked_e32_gradients.py) · [Stage audit](../../../../benchmarks/report_masked_e32_gradients.py) · [Outcome audit](../../../../benchmarks/report_e32_gradient_outcomes.py) · [Tests](../../../../tests/test_masked_e32_gradients.py)

## Training recipe

Use the [per-sample masked-byte experiment](../per_sample/README.md) and its [training protocol](../protocol.md) with 49,107,212 parameters. Each of six D512 blocks has eight D64 heads, a shared H512 SiTU and 32 H128 SiTU experts. RMS prenorm, QK RMSNorm, FP32 rotary tables and bidirectional BF16 attention are fixed. Each 512-position sample gets its own FP32 Sinkhorn calculation. QB and repair pool the 16 samples. Each token uses four distinct experts and each expert receives exactly 1,024 slots.

The training graph uses BF16 weights backed by FP32 masters. The baseline quantizes QKV, O, shared SiTU and routed SiTU for NVFP4 forward and backward. The E32 schedule uses square 16×16 expert weights with current outer factors, optimizer-published maxima and the registered fused backward. Inputs to the optional MXFP8 paths use the same BF16 source. The reference uses saved MXFP8 SiTU and the screened MXFP8 linear plans. Both use the same masks, routing policy, loss, FP32 norm reduction, global clip of 1, and optimizer schedule. See [NVFP4 arithmetic](../../../moe_precision.md) and the [archived kernel records](../per_sample/).

HOME GPU 0 uses AdamW throughout. GPU 1 uses five-step Muon with Nesterov for the hidden matrices, with AdamW for router, embedding and remaining weights. Each head and each expert gate, up and down matrix has its own logical optimizer view. We keep the training implementation and its learning rates fixed. Comparisons within each recipe hold the board constant. The two recipes have different training states after the first step.

## What changed

At each projection the diagnostic graph computes two local outputs and sends the native NVFP4 output downstream. Backpropagation sends the same arriving derivative into both paths. Each input, weight and selected-score derivative has its own switch. This uses a device-resident flag per choice and a single compiled CUDA graph per recipe. It preserves stochastic NVFP4 work even when its derivative is unused. The dual graph has extra computation and memory overhead. Its timings cannot establish performance for a production implementation.

Both expert implementations use the same slot IDs, inverse map and selected routing scores. The local SiTU substitute evaluates its MXFP8 preactivations at that input, including the hidden derivative used to form gate/up dW. Thus a change incorporates the whole local surrogate derivative. The scored network forward remains NVFP4. The comparison uses MXFP8 as a reference, with its own approximation error.

| Key | Derivatives supplied by the MXFP8 path |
|---|---|
| nv | None |
| all | All nine switches, including selected routing scores |
| dw | All four weight switches, covering QKV, O, shared and routed branches |
| dx | All four input switches plus the selected-score derivative |
| routed_dw, shared_dw | Weight derivatives for gate, up and down of one branch |
| routed_dx, shared_dx | Input derivative of one branch, excluding the derivative through the router |
| qkv_dw, out_dw | QKV or O projection weight derivative |
| qkv_dx, out_dx | QKV or O projection input derivative |
| route | Derivative with respect to the selected routing scores only |
| mx | Independent end-to-end MXFP8 training and evaluation control |

The score derivative affects the router parameters and the input gradient through the differentiable transport. The discrete expert selection stays outside differentiation. Changing dW alone leaves upstream raw derivatives fixed, but can alter the global clipping coefficient.

## Single-update replay

For seeds 741, 742 and 743, reconstruct the original NVFP4 trajectory and compare 13 backward policies at [25 steps](../../../../benchmarks/trace_masked_e32_gradients.py) per run. Take the actual NVFP4 state before each sampled step. Restore model parameters, FP32 masters, optimizer moments and counters, published expert maxima, training cursor and random state for each alternative. Require equal batch scores, assignment IDs, selected routing weights and post-step random state. Keep only the original NVFP4 step. Verify all 1,500 training losses, accuracies and pre-clip gradient norms plus final held-out metrics against the archive.

Each .npz contains aggregate squared reference norm, squared candidate norm and squared difference. Axes are step, candidate, stage, block, matrix and statistic. In each block the order is 8 Q, 8 K, 8 V, O, shared gate, up and down, 32 pairs of routed gate and up, 32 routed down, router projection and expert tokens. Only the first 124 matrices contribute to hidden totals. The two router matrices use AdamW and have no Nesterov measurement. Scalar router parameters, embeddings and norms contribute to the global clip but stay outside these groups.

The stages are pre-clip gradient, clipped gradient, updated first moment, BF16 Nesterov input for Muon, actual FP32 master change, and BF16 model change measured in FP32. Nesterov is reconstructed from the clipped gradient and actual updated momentum with the trainer's interpolation rule. Master changes include decoupled decay. BF16 deltas can differ sharply near rounding thresholds. They measure a single step relative to the original BF16 weights.

For a reference vector u and candidate v, report ‖v−u‖/‖u‖, ‖v‖/‖u‖ and their cosine. Pool squared components within each group before division. Early means ten sampled steps through 64, late means eleven sampled steps from 384 to 1,500. Each window uses the median over the three seeds and sampled steps. The discrepancy and reference shares are means of the per-state fractions of squared energy. The observed states are correlated. [Expert statistics](experts.csv) omit jointly zero gradients from per-matrix ratios, count them separately and include them in total energy. Effective count is the reciprocal of the sum of squared expert energy fractions within a block. V spikes count head instances whose raw gradient norm exceeds 1.10 times the reference.

## Training from initialization

Train eight choices per seed and optimizer for 1,500 updates, 12,288,000 positions and 1,848,000 masked targets each. Check the baseline histories and native and common validation at steps 12, 384, 756, 1,128 and 1,500 against the archive. Each intervention must reproduce its first-step replay, complete with finite metrics and optimizer state, and end with the same RNG as NVFP4. The interventions then have their own learned weights and assignments.

The primary score covers 157,696 additional masked targets on 128 separate batches immediately before the original validation window. The secondary comparison averages updates 1,128 and 1,500 on the original 19,712 hidden targets. Native evaluation uses each training forward. The common evaluator copies each model into the MXFP8 graph for scoring and restores the original tensors exactly. A common readout can also change routing. Negative loss differences favor the intervention. Report arithmetic means, paired sample standard deviations and the count of seeds improved. The two validation windows share the same training histories.

## Next-batch routing

After one changed update, apply the identical NVFP4 forward on the next input batch. At step 1,500 use the first validation batch. Compare to the corresponding forward after the all-MXFP8 derivative update. The next forward does not advance the optimizer. Only the native update enters the continuing trajectory. Check its full history again. Compare expert sets, ignoring slot order. One lost slot out of four contributes 25% lost slots and one changed token. Masked and visible denominators are 4,928 and 27,840 slots per block. Block zero in the CSVs aggregates all six blocks. Count supervised positions assigned to each expert on the original batch, and compare zero counts against both backward formats' last-block gradients.

## Reproduce

Start at the repository root using the matched [HOME environment](../../masked_dense/directions/gradients/trace/protocol.md) and the original TinyStories byte shard. Use a fresh directory shared by both workers. Set board to 0 for AdamW and 1 for Muon. Run these commands for each board.

```bash
export CUDA_VISIBLE_DEVICES="$board" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.trace_masked_e32_gradients "$board" "$out"
python -P -m benchmarks.learn_masked_e32_gradients "$board" "$out"
python -P -m benchmarks.route_masked_e32_gradients "$board" "$out"
```

Rebuild the tables and offline dashboard with `python -P -m benchmarks.report_e32_gradient_outcomes --root "$out"`. The report checks archived histories, run identities and measurement source hashes. Run `python -P -m pytest -q tests/test_masked_e32_gradients.py` to check the repository evidence and the switch logic.
