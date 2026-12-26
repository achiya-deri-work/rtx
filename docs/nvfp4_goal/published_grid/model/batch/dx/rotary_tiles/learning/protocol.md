# E128 router projection training protocol

Compare only the router latent projection on the [32K E128 schedule](../protocol.md). The training linears use NVFP4 in both directions. Use the two-tile QK adjoint and the shared SiTU gradient in both arms. The router uses the original FP32 projection or BF16 inputs with FP32 output and BF16 projection gradients. The expert dot, Sinkhorn and quota repair settings stay fixed. The independent common BF16 evaluation model uses the FP32 router in both cases.

Run Muon on HOME GPU 1 and AdamW on GPU 0. Use the same physical GPU within a pair. Avoid comparing optimizer timings across GPUs. For each optimizer, train seeds 711, 712, 713 in that order, first FP32 router then BF16 projection within each seed. The frozen 32K TinyStories streams are the [same as the earlier H128 study](../../learning/protocol.md). Check the initial model, data and holdout hashes against that study for each arm. Require the first 524 Muon observations at seed 711 to reproduce the corresponding speed run. The speed runs used Muon only.

Each run has 3,000 fixed updates and held-out evaluation every 100. Compare paired native loss, accuracy and common BF16 metrics at equal tokens. The primary summary averages the five measurements at steps 2,600 through 3,000 within each seed. Also evaluate the BF16 projection candidate at each control's five measured GPU time budgets within 0.2%, with up to 4,500 updates. Timers start after update 100 and include clipping and optimizer work. Preserve all seeds. Report paired changes and individual outcomes without treating a nonsignificant difference as proof of equivalence. Use the interleaved short runs for speed ratios.

Run from the repository root with the [same environment](../protocol.md), using a separate process on each device.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
CUDA_VISIBLE_DEVICES=1 python -u -m benchmarks.train_situ_router_projection muon
CUDA_VISIBLE_DEVICES=0 python -u -m benchmarks.train_situ_router_projection adamw
```
