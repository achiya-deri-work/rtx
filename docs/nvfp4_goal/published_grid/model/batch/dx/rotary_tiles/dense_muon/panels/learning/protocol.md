# E128 training with registered panels

Use the [registered 32K record](../update1registered.json) for both precision arms, including its shared BF16 router projection, wide quota repair and gradient sharing. Use the same 165.6M parameter decoder, D768 with four blocks, 128 H128 experts, top four, H512 shared branch, deterministic BF16 attention, QK normalization, FP32 rotary tables and 512 causal targets per example. The attention projections, shared and routed SiTU linears use MXFP8 in both directions for the control and NVFP4 in both directions for the candidate. The two schedules with panels are fixed before training. Independent per-layer tuning is a separate experiment.

Test grouped five-iteration Muon with AdamW for the remaining parameters on HOME GPU 1 and AdamW only on HOME GPU 0. Do not compare optimizer speeds across cards. Run all three MXFP8 seeds first and freeze the sample standard deviations of their native endpoint loss and accuracy as margins within each optimizer. Then run the corresponding NVFP4 seeds. The cold compilation and graph setup are excluded from time matching.

Follow the [32K stream protocol](../../../../learning/protocol.md) for ordered seed 711 and shuffled seeds 712 and 713. Verify weights at initialization, input and validation hashes and the initial common BF16 readout within each seed. Require the 524-step Muon prefix on seed 711 to match the registered comparison within each precision. Compare each NVFP4 history with the [earlier BF16-router study](../../../learning/README.md) for the same optimizer and seed. Report any difference.

Measure held-out native and common BF16 loss and accuracy every 100 steps through step 3,000, with 32,768 targets per step. Use the mean of steps 2,600 to 3,000 per seed as the primary late window. After the untimed first 100 steps, accumulate GPU time including clipping and updates. Require NVFP4 measurements within 0.2% of each of those five MXFP8 times, using up to 4,500 steps. Keep equal-token and equal-time summaries separate. Report the first observed NVFP4 readout that matches both MXFP8 endpoint metrics and holds through the last observation. Three seeds cannot establish general equivalence.

Use the [same environment](../../protocol.md) and from the repository root run each command on its designated GPU.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
CUDA_VISIBLE_DEVICES=1 python -u -m benchmarks.train_situ_panels muon
CUDA_VISIBLE_DEVICES=0 python -u -m benchmarks.train_situ_panels adamw
```
