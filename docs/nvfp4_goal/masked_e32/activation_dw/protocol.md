# First two blocks of E32 · experimental protocol

[Analysis](README.md) · [Interactive comparison](index.html) · [Earlier local replay](../selective_dy/README.md)

## Hypothesis

In the previous late-state replay, quantizing X alone in dW = dYᵀ X caused substantially more error after the Muon solve than quantizing dY alone at V and O in the first two blocks. Raw dW differences were similar. We test whether changing only X improves learning and whether this ranking survives the actual training optimizer. The isolated comparison uses one FP32 multiplication path for all combinations of the two operands.

## Model and data

Use the [same E32 model and schedules](../stack/README.md). Six bidirectional blocks use width 512, eight heads of width 64, QK RMSNorm, RMS prenorm, FP32 rotary tables, BF16 attention, a shared width-512 SiTU expert and four selected width-128 experts from 32. Sinkhorn runs per sample with pooled quotas and repair. All interventions retain the standard NVFP4 forward pass. The MXFP8 control changes both SiTU and projection linears.

Each run starts from the archived initialization for seed 741, 742 or 743, with matched examples and masks. Training uses 16 sequences of length 512 per update for 1,500 updates, or 12,288,000 byte positions. There are 77 hidden targets per sequence. AdamW runs on HOME GPU 0 and Muon plus AdamW runs on HOME GPU 1. Both are RTX 5090s. Optimizer parameters, clipping, grouping, decay and schedule stay fixed.

The new primary readout uses 256 batches with 315,392 hidden targets immediately before the previous two windows of 128 and 16 batches. Mask seed 19875 differs from both earlier evaluations. The training prefix ends before the new window. The source is the same TinyStories byte-token file. The windows are disjoint in positions and can contain similar text. This supplies new evaluation data for the same three training seeds.

Each model is scored on both larger windows under its native forward precision and with its learned parameters temporarily loaded into the same compiled MXFP8 evaluator. The latter separates deployment rounding from training differences. The 16-batch window is evaluated at updates 12, 384, 756, 1,128 and 1,500. The late score averages its last two evaluations. [Seed results](seeds.csv) · [Checkpoint results](checks.csv)

## Interventions

Only the first two V and O weight gradients change in the operand study. For V, X is the normalized block input and V occupies the final 512 rows of the fused QKV weight. For O, X is the attention output before projection. The layer weight address identifies the block. Each targeted product uses the original 8,192 tokens. No input derivative, Q or K gradient row, SiTU derivative, routing operation or forward activation is directly rewritten.

| Key | X used for V dW | X used for O dW | dY for both | Multiplication |
|---|---|---|---|---|
| nv | NVFP4 | NVFP4 | NVFP4 | Native |
| decoded | Decoded NVFP4 | Decoded NVFP4 | Decoded NVFP4 | FP32 |
| v | Original | Decoded NVFP4 | Decoded NVFP4 | FP32 |
| o | Decoded NVFP4 | Original | Decoded NVFP4 | FP32 |
| vo | Original | Original | Decoded NVFP4 | FP32 |
| dy | Decoded NVFP4 | Decoded NVFP4 | Original | FP32 |
| both | Original | Original | Original | FP32 |

Original values are the BF16 operands at that projection in the current model. Each decoded operand uses the actual E2M1 payload and E4M3 group scale with its FP32 outer factor from the native NVFP4 dW pack. V uses the same outer factor as the rest of QKV. We run the product in FP32 with highest matmul precision, round to BF16 and select the target rows before computing the global clip factor. All other gradients flow through the original graph. A change to clipping can affect other parameter updates.

Two extra controls are full MXFP8 (`mx`) and [two-choice QK and O packing](../selective_dy/README.md) for dX alone in all six blocks (`qko_dx`). The dX change uses native NVFP4 products. The previous study measured its throughput. The diagnostic graph computes both native and shadow dW, so this study makes no speed claim.

## Checks

The [training harness](../../../../benchmarks/train_e32_activation_dw.py) requires exact agreement with the prior MXFP8, NVFP4 and two-choice dX histories, the five previous checkpoints and final evaluations on the prior 128-batch window. Source files, plan, controls, initialization, masks, training bytes and held-out inputs have recorded hashes. The additional window can be verified against the original corpus.

An initial diagnostic attempt released the external decode table after CUDA Graph capture. Its decoded control diverged immediately. Those outputs were excluded. The graph owner now holds the table for the entire run. Before each seed, native → decoded → native must reproduce native gradients exactly on return, and every decoded relative difference must be below 1%. We check the table after each run. The [tests](../../../../tests/test_e32_activation_dw.py) also compare against a second decoder across every operand combination.

The [optimizer replay](../../../../benchmarks/replay_e32_activation_dw.py) saves the NVFP4 state before each sampled step. Parameters, optimizer tensors, expert peaks, token cursor and random state are restored before each alternative. At steps 1, 16, 64, 384, 756, 1,128 and 1,500 we check identical forward metrics, equal RNG consumption, equality of every untargeted raw gradient, correct composition of individual switches, agreement of decoded and native products within 1% and exact return to the NVFP4 trajectory. The optimizer runs its normal update with the clip factor produced by each intervention. The reconstructed Nesterov input uses the actual new momentum and BF16 rounding, while master updates are measured directly.

The numerical reference for the replay is `both`. This keeps the rest of backward NVFP4. For layer 0 in the CSV we sum squared errors and reference energies over blocks 1 and 2 before taking their square-root ratio. Layers 1 and 2 are also reported individually. The early median covers 9 seed-step combinations, the late median 12. Repeated observations of a single model are correlated. [All matched states](states.csv) · [Medians by stage](stages.csv)

[Training intervals](training.csv) report the loss, absolute loss difference from native NVFP4, median and 95th percentile pre-clip norm, maximum and clipping frequency in seven nonoverlapping intervals. The first metric change in the seed table is the earliest update where reported loss, accuracy or gradient norm changed. Individual tensor values can already differ even when these three metrics are equal.

[Interactions](interactions.csv) use the two complete two-factor comparisons. First we restore the input of V and the input of O individually and jointly. Then we restore the inputs of both and the incoming gradients of both. Each comparison starts at the decoded control. Within one seed, the interaction is the joint change minus the sum of the individual changes. The marginal effect of an operand averages adding it first and adding it second. These are descriptive comparisons across nonlinear training trajectories.

[Paired comparisons](pairs.csv) report trial minus base, paired sample standard deviation, favorable seed counts, and the lowest and highest mean after dropping one seed. Lower loss is better. Accuracy differences use percentage points and higher is better. There are only three independent seeds per optimizer.

## Reproduction

From the repository root, use the qualified Torch 2.15.0+cu132 environment with the HOME plans and earlier controls present. For a new run, use an empty directory. The processes below can run separately on their assigned boards.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
output=$(mktemp -d)
for board in 0 1; do
    export CUDA_VISIBLE_DEVICES="$board"
    python -P -m benchmarks.train_e32_activation_dw "$board" "$output"
    python -P -m benchmarks.replay_e32_activation_dw "$board" "$output"
done
python -P -m benchmarks.report_e32_activation_dw --root "$output" --corpus training_data/tinystories-train-00000.byte_tokens.npy
```

To verify the archived data and regenerate the dashboard, omit `--root`. Omit `--corpus` when the byte file is unavailable. The report validates stored hashes in either case. Run the regression tests with the following command.

```bash
python -P -m pytest -q tests/test_e32_activation_dw.py tests/test_e32_activation_archive.py
```
