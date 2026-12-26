# D1024 paired training protocol

[Training driver](../../../../../../../../benchmarks/train_tail_thorough.py) · [Record checks](../../../../../../../../benchmarks/report_tail_learning.py) · [Schedule selection](../README.md) · [Prenorm implementation](../../situ_norm/protocol.md)

## Question

Do changes to the learned model or to the precision used for evaluation account for the fixed-data NVFP4 gap? What happens if the faster arm gets the same steady training time? Report both seeds and average five late observations within each seed. The two seeds use the same corpus order. Repeated checkpoints share the same holdout and are correlated. Two seeds do not establish equivalence.

## Workloads

Both jobs use the same eight-layer causal decoder with width 1024, intermediate 2560, head size 64, 512-byte sequences, tied embeddings and a BF16 LM head. RMS prenorm, QK normalization, FP32 RoPE and BF16 causal SDPA are common. All hidden linears use their training format in both directions. NVFP4 uses 4/6, stochastic gradient preparation and SiTU rotation. The fused RMSNorm path emits packed activations and saves inverse RMS. Both graph captures include FP32 masters, global norm clipping to 1, optimizer and BF16 refresh. Learning rate stays at 0.0003, matching the short replay study.

- **Muon** uses 64 sequences and 32,768 targets per step. Q, K and V heads are separate, as are gate and up. The optimizer uses five Newton–Schulz steps, Nesterov momentum 0.95, AdamW-matched LR scaling and AdamW for other parameters. Each board selects zero-workspace cuBLASLt products passing the reference checks. Both arms use the same solver.
- **AdamW** uses 32 sequences and 16,384 targets per step with fused Torch AdamW. The batch difference precludes attribution of cross-recipe effects to the optimizer alone.

Each initialization stays on one board throughout. GPU 0 uses seed 713 and starts with MXFP8. GPU 1 uses seed 714 and starts with NVFP4. We alternate the order after every pair of chunks of up to 50 updates. Source data are consecutive 513-byte examples from the local TinyStories byte stream. The last 1,024 examples form a disjoint holdout of 524,288 prediction targets shared across all evaluations. This is a held-out slice of the same source file. No official test set or new domain is involved.

## Budget and checks

Use the seven recorded component winners for each board and recipe. Compare the compiled decoder loss, gradient direction and random consumption to eager execution before timing. The first 53 updates must reproduce that board's archived schedules, initialization, per-step metrics, state hash and random state. Validation reruns the model on shared live parameters through native and common evaluation paths, leaving the training RNG unchanged. For the MXFP8 arm its native readout is already the common MXFP8 path. The BF16 control executes ordinary decoder modules. Metrics use next-byte cross-entropy and top-one accuracy on every target.

Five setup steps are common to both runs and excluded from timing. CUDA events measure complete replay chunks, including device batch copies, metrics and optimizer work. The reference stops at update 1,200. Readouts occur at 53, 200, 400, 517, 700, 900, 1,000, 1,050, 1,100, 1,150 and 1,200. After the paired stream, NVFP4 alone continues on the next contiguous examples. Stop near the measured cumulative times of the last five MXFP8 checkpoints. The driver rejects an error larger than 0.2% at any of those five points. The timer excludes compilation, tuning, initial warmup, validation, CPU reporting and checkpoint I/O. Equal GPU time here describes steady training and permits extra data. It does not include startup overhead.

Run on the original boards in the same Torch 2.15 environment as the [short comparison](../../protocol.md). Use a fresh output path. Set the GPU to 0 or 1 and use m32 for Muon or a16 for AdamW.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=0
speed=docs/nvfp4_goal/tail/precision/batch/speed
name=d1024-m32-$CUDA_VISIBLE_DEVICES.json
python -m benchmarks.train_tail_thorough "$speed/$name" "results/learning/$name"
python -m pytest -q tests/test_tail_learning.py
python -m benchmarks.report_tail_learning --verify-data
```

The report command rechecks the archived records in this directory and regenerates three CSVs and the self-contained chart. It verifies input digests against the corpus when using the flag above. The JSON files record validation per batch and training metrics per update. They contain no model checkpoints.

[Checkpoint pairs](points.csv) include the five additional time comparisons per seed. [Late means](late.csv) average metrics over five readouts per seed, while step counts and elapsed time refer to the endpoint. [Runtime](runtime.csv) uses total targets divided by cumulative GPU time for updates 6–1,200. Its percentiles are over 25 chunk averages per arm. The steps column includes extra updates for equal time. Memory columns give incremental peak allocation above the baseline before constructing each model, separately during compiler checks and during warmup and graph capture. Setup seconds include model construction, verification and capture with schedules already chosen.
