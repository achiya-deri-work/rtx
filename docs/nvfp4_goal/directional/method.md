# Two orientations from one load

The [CuTe packer](../../../benchmarks/situ_directional.py) replaces only the routed expert weight conversion. Each warp reads one 16 × 16 BF16 tile. Each lane owns eight values. A lane pair compares reconstruction error for two E4M3 block scales derived from the peak divided by 6 and by 4. Ties keep /6. The warp then transposes the original BF16 values in registers using byte permutes and XOR shuffles, and refits along the other direction. Both packed outputs go to the existing GEMM layouts. The forward and input-gradient products can now see different rounded weights. The weight-gradient product uses the original operand recipe. There is no added GEMM or persistent buffer.

## Why try it?

The [frozen probe](probe.csv) samples 16 full experts in each of four layers per checkpoint. The same expert indices supply gate, up and down. The table gives equal weight to each layer and matrix family. Each value uses relative Frobenius error against BF16, with products accumulated in FP64.

| Checkpoint | Square | Row F | Column B | Difference F vs B divided by weight norm | Square product | Directional product |
|---|---:|---:|---:|---:|---:|---:|
| Muon | 11.11% | 8.70% | 8.70% | 11.97% | 11.15% | 8.73% |
| AdamW | 11.12% | 8.71% | 8.70% | 11.99% | 8.06% | 6.21% |

For a linear layer with weights W and objective ½‖Wx‖², the exact input gradient is WᵀWx. Using the row fit F and the column fit B yields BᵀFx. With isotropic inputs, the ratio of RMS gradient error to RMS exact gradient is ‖BᵀF − WᵀW‖F / ‖WᵀW‖F. This is the last column. The square comparison substitutes the same decoded square matrix in both places. The directional product is closer in this toy problem despite the difference between the two matrices. Training introduces nonlinear gates, different gradients, changing weights and optimizer state. Only the [paired training test](protocol.md) measures their combined effect.

## Reproduction

From the repository root use the [control environment and data](../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/neighbors/protocol.md). Each optimizer checks the original physical device. The full report uses the archived ordinary NVFP4 and MXFP8 trajectories and the original TinyStories byte file. The [optional frozen probe](../../../benchmarks/probe_situ_directional.py) uses the [prefill checkpoint procedure](../trained_inference/transfer/prefill/e128/protocol.md) with adamw.pt and muon.pt in the same directory.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_directional.py
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_directional adamw "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_directional muon "$out" &
muon=$!
wait "$adam" && wait "$muon"
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_directional "$out"
```

The [report](../../../benchmarks/report_situ_directional.py) checks the driver, kernel, protocol and control fingerprints. It verifies matching initial weights, common untrained readout, device, 3,000-step data and validation hashes, and reconstructs the consumed stream including each time extension. It checks the timing sequence and late budgets, both bank constructions and all four inline RNG transformations per block. The [CUDA Graph tests](../../../tests/test_situ_directional.py) cover both orientations with and without panel ordering, including interleaved gate/up, zero, tiny and outlier inputs.
