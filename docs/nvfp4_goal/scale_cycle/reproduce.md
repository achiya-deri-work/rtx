# Reproducing the scale-cycle comparison

Run from the repository root with the [original E128 environment and control recipe](../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/neighbors/protocol.md). Use the original Torch 2.15.0+cu132, CuTe DSL 4.9 and TinyStories byte stream. Each optimizer checks its device UUID. The archived ordinary NVFP4 and full MXFP8 controls must be available at their original paths.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_scale_cycle adamw "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_scale_cycle muon "$out" &
muon=$!
wait "$adam" && wait "$muon"
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_scale_cycle "$out"
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_scale_cycle.py
```

The [training driver](../../../benchmarks/train_situ_scale_cycle.py) updates a four-element FP32 tensor from the optimizer step within graph replay. Before decoding a weight, the block scale is rounded to E4M3 against the current modified outer factor. Both matrix orientations consume the same rounded weights and matching outer factor. Inductor can see the factor multiplication. The training graph still uses the inline random draws for all four projection families. The first 100 ordinary updates are a control check, including the graph replay. Host evaluation restores unit multipliers while leaving the step counter and generator state untouched. The next training replay looks up the correct phase again.

The [report](../../../benchmarks/report_situ_scale_cycle.py) checks source and protocol hashes, device, initial weights, steps, the first 100 metric triplets, token hashes, validation pair and phase at each checkpoint, budgets and metadata. It reconstructs the full training order for each seed and verifies the frozen control margins. Run `python -m benchmarks.report_situ_scale_cycle` to regenerate the archived tables and self-contained viewer from the repository root. The last five readings within a run have one shared initialization. They contribute one mean per seed.

## Separate frozen-weight calculation

The [CPU probe](../../../benchmarks/probe_situ_scale_cycle.py) uses the original [E128 prefill snapshots](../trained_inference/transfer/prefill/e128/protocol.md). These checkpoints precede the inline training schedule. They provide representative trained tensors for the rounding calculation. No checkpoint enters the training runs. Use the directory containing `muon.pt` and `adamw.pt` from the snapshot procedure.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 python -m benchmarks.probe_situ_scale_cycle "$work" "$out/probe.csv"
```

Check the hashes of the full BF16 states against both prefill records. Use the actual maximum over each weight bank, and sample 16 different 16×16 tiles per expert, layer and bank. The same 2,048 tiles within a bank are used in all eight phases and in the ordinary control. The probe rounds the two candidate scales to E4M3, rounds FP4 by an independent nearest-even grid, and chooses the candidate with less squared reconstruction error on each tile.

For a frozen tile, write the ordinary error as e₀ and the eight phase errors as eᵢ. The probe records mean ‖eᵢ‖² / ‖e₀‖², ‖mean eᵢ‖² / ‖e₀‖², and the average cosine between adjacent phase errors including wraparound. The aligned component is the dot product of error with the original weights divided by their squared norm. The analysis averages bank ratios equally. It describes repeated quantization of fixed weights. Actual updates change weights, token assignments and activations.
