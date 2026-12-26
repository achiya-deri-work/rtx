# Rotation, 4/6 and offline weight fitting on larger checkpoints

[Complete trained MoE prefill](prefill/README.md) · [Checkpoint differences](effects.csv) · [Original small-model calibration study](../README.md) · [Earlier randomized Hadamard training](../../projection_direct/hadamard_fit/README.md)

**Keep unrotated 4/6 for these checkpoints.** The mean cost of introducing rotation was larger with 4/6 than with /6 by 0.000292 loss. The sign varied across checkpoints. Even after rotation, retaining 4/6 gave lower loss than plain /6 on 11 of 12 checkpoints. These models trained with unrotated 4/6, so a change of basis at evaluation can also disrupt adaptation to those original grids.

| Model and optimizer | 4/6 | /6 | Rotated 4/6 | Rotated /6 | Calibration change |
|---|---:|---:|---:|---:|---:|
| Dense Muon | 0.883039 | 0.884083 | 0.884348 | 0.884602 | −0.000071 |
| Dense AdamW | 1.040031 | 1.039993 | 1.039850 | 1.040014 | +0.000040 |
| MoE Muon | 0.922013 | 0.923500 | 0.924338 | 0.925312 | +0.000415 |
| MoE AdamW | 1.012144 | 1.012350 | 1.012299 | 1.012437 | −0.000072 |

Each row averages three checkpoints. Offline projection fitting reduced loss on just 6 of 12 checkpoints with a mean increase of 0.000078. The earlier improvement on four small-model checkpoints did not transfer consistently to this cohort. Keep fitting experimental.

## Method

These are readout interventions on trained NVFP4 checkpoints. Training with the modified packer could give different results. Keep these observations separate from the [last-block training screen](../../tail/README.md), which changes initialization and trains through its numerical policies.

- Two architectures from the [training matrix](../../matrix/README.md) use dense D1024 with eight blocks and 96,768,000 parameters or D768 with six blocks, 81,920,268 parameters and 32 routed H128 experts, top four and one shared H768 expert. For each use Muon and AdamW recipes and seeds 711–713. The Muon recipe keeps AdamW for the remaining parameters. All 12 checkpoints were newly trained for 600 updates with the original matrix initialization. Archived controls supply the model and data identities. These runs do not assume training replays an archived trajectory exactly.
- At each checkpoint the comparison fixes the model and all 131,072 targets. The frozen NVFP4 path must reproduce its own native held-out result, plus exact expert assignment membership on the routed model. Compare the common BF16 readout to its recorded endpoint. Each MoE layer routes a single flat pool of 8,192 tokens. Results apply to this batched setting.
- The [CuTe operand packer](../../../../benchmarks/eden_transfer_rotate.py) assigns one lane to each group of 16 values and eight lanes to each 128-channel butterfly. It applies the same signs and orthogonal transform to inputs and weights along K. Projection outputs use the same selected NVFP4 product plans across both scale policies and orientations. Signs differ by projection. Average mask seeds 31, 73 and 111 within each checkpoint. The unrotated 4/6 probe must reproduce the frozen baseline. [Tests](../../../../tests/test_eden_transfer_rotate.py) compare decoded operands with an independent grid under zeros, extreme values and ordinary BF16 inputs.
- /6 chooses the rounded E4M3 block scale from amax divided by six. 4/6 also constructs the /4 candidate and takes the lower sum of squared errors within each group. Compare loss with rotation minus loss without rotation separately for /6 and 4/6. The interaction subtracts the /6 effect from the 4/6 effect. A positive interaction means rotation had a worse relative effect with 4/6. It does not say which policy had lower absolute loss.
- The offline calibration comparator fits projection weights once from the first 32,768 training targets. As in [the original study](../README.md), it leaves activation packing, operand layouts and runtime kernels unchanged. MXFP8 and linear BF16 replace only QKV and O forwards. The full BF16 readout also changes the SiTU MLPs. Raw scores include batch-level accuracy, loss and per-layer overlap with native routed assignments.
- Both cards tuned all three shapes in dedicated caches using the extensive search policy. The evaluation workers reload the two setup checkpoints per card and verify the output fingerprints. The quality experiment shared GPUs with our depth comparison. No speed claim is based on these measurements.

## Reproduction

Use a fresh output directory with the original training matrix records available, Torch 2.15, CuTe 4.9 and the local training byte file. The setup uses both HOME RTX 5090s. The report runs from the archived JSON without accessing the local checkpoint tensors.

```bash
out=$(mktemp -d)
for g in 0 1; do
  (
    set -e
    export CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8
    for task in save_eden_transfer eden_transfer evaluate_eden_transfer; do
      python -m "benchmarks.$task" "$out/states" --out "$out/results" --shard "$g"
    done
  ) &
done
wait
python -m benchmarks.report_eden_transfer --out "$out/results"
```
