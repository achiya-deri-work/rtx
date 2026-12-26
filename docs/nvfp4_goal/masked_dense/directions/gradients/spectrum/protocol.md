# Replaying the Muon solver

Use the same [training setup](../trace/protocol.md) as the full gradient trace. All comparisons start from the same native NVFP4 pre-update state, optimizer buffers, RNG, data and NVFP4 forward. QKV, O and SiTU switch their backward precision together. Attention itself is BF16. The reference below uses MXFP8 backward. The native path uses NVFP4 backward. A third path uses native dX and MXFP8 dW. The third path lets us compare local dW implementations at fixed dX. The differences include any change to global clipping.

The native trajectory must reproduce the full saved history exactly. The raw, optimizer and master statistics at each sampled update must also match the corresponding archived tensors of statistics exactly before analysis. Reports verify the parent hash, source hashes and reconstructed statistics. The 11 late samples from step 384 through 1,500 and three seeds give 33 observations per optimizer. They are repeated measures, with the model weights shared within each comparison. Pool squared norms across the selected matrices before taking ratios. Report medians over observations. AdamW and Muon follow separate training trajectories.

## Matrix directions

[Source](../../../../../../benchmarks/trace_situ_spectrum.py) · [Report](../../../../../../benchmarks/report_situ_spectrum.py)

For each block, separate gate and up and logically transpose down. Each resulting matrix is 1,280 by 512. Use the BF16 Nesterov input for Muon and the FP32 first moment for AdamW as the anchor. Solve the symmetric eigensystem of its 512 by 512 Gram matrix in FP64 and order the directions by decreasing eigenvalue. Use each backward format's basis in turn. Project the matrices in FP32 with TF32 disabled. The sum over all bands must reproduce the corresponding squared norm within a relative tolerance of 1e-5 and an absolute tolerance of 1e-24.

Each spectrum archive contains 16 updates, two bases, the stages in its metadata, five quantities, 18 matrices in block order and eight bands. The five quantities are reference, native, native minus reference, native minus the mixed path and the mixed path minus reference. Their squared norms measure energy. The local and propagated differences add as vectors. Their squared norms generally do not add because they can be correlated.

For the Muon intervention, let A and B be the reference and native Nesterov inputs. For each top-r subspace with projector P, set T = (B − A) P. Feed A + T and B − T separately into the actual BF16 solver. The first keeps only the difference in the leading subspace. The second keeps its complement. The edited inputs are rounded back to BF16. Report the norm of the solver change from the reference divided by the native solver discrepancy. The nonlinear solver means these ratios cannot be added. The edits array holds squared distances by step, basis, rank (8, 32, 128, 256), choice and matrix. No edited update enters training.

## Arithmetic check

[Source](../../../../../../benchmarks/trace_muon_iterations.py) · [Grouped optimizer](../../../../../../benchmarks/g2detr_grouped_muon.py)

At all 25 sampled Muon updates, start from the actual BF16 Nesterov inputs. Compare the exact optimizer implementation to an FP32 replay of the same normalization and five polynomial iterations, with TF32 disabled. Iteration zero is after Frobenius normalization per logical matrix. Each head of Q, K and V is independent. O stays whole. Gate, up and down each have their own solve. Both BF16 outputs must equal the original solver outputs element for element. This isolates arithmetic from normalization onward. It cannot rule out errors from earlier casts or gradients.

The iteration archive axes are step, iteration, comparison, layer, logical matrix and squared statistic (reference, test, difference). The four comparisons measure the backward format difference in BF16 and FP32, followed by BF16 versus FP32 on each fixed input. Each column divides by its own reference norm.

## Reproduction

Use a new output directory in the [HOME environment](../../../../masked_e128/protocol.md). Run the two Muon probes sequentially on the same board.

```bash
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.trace_situ_spectrum adamw "$out" &
first=$!
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.trace_situ_spectrum muon "$out"
wait "$first"
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.trace_muon_iterations "$out"
python -P -m benchmarks.report_situ_spectrum --root "$out"
OMP_NUM_THREADS=2 python -P -m pytest -q tests/test_situ_spectrum.py
```
