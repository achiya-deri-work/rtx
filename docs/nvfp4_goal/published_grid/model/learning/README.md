# H128 sparse training at equal data and GPU time

[Interactive training curves](index.html) · [Frozen protocol](protocol.md) · [Per-seed results](points.csv) · [Cohort statistics](summary.csv) · [Timing and memory](runtime.csv) · [Sensitivity](sensitivity.csv)

**E128 AdamW is the one clear late-window win for NVFP4 at equal GPU time on this token order.** All three seeds improved loss and accuracy. E128 Muon and E64 AdamW favored MXFP8 on all three seeds. E64 Muon was sensitive to the last checkpoint. No pair of recipes cleared both predeclared fixed-step quality limits. None of these four models and optimizer combinations reached the 1.30× training throughput target.

## Held-out learning

Each pair of numbers gives **loss per byte / next-byte accuracy**. The reference accuracy is a percentage. Differences are NVFP4 minus MXFP8 in loss units and percentage points. Lower loss and higher accuracy favor NVFP4. Late means average five observations in each seed, then average seeds. Loss wins count seeds at equal time.

| Model | MXFP8 native | Equal data Δ | Equal time Δ | Loss wins | Equal time Δ with BF16 evaluation |
|---|---:|---:|---:|---:|---:|
| E64 Muon | 0.81996 / 74.640 | +0.00460 / −0.105 | −0.00049 / +0.066 | 2/3 | −0.00183 / +0.134 |
| E128 Muon | 0.70427 / 77.948 | +0.01034 / −0.320 | +0.01505 / −0.358 | 0/3 | +0.01298 / −0.285 |
| E64 AdamW | 0.92701 / 71.274 | +0.00471 / −0.189 | +0.00589 / −0.097 | 0/3 | +0.00472 / −0.070 |
| E128 AdamW | 0.80787 / 74.810 | −0.00636 / +0.254 | −0.01791 / +0.606 | 3/3 | −0.01912 / +0.674 |

**Muon.** At equal time E64 changes sign across initializations. Its three loss differences were −0.00822, +0.02019 and −0.01344. On E128 the loss differences were +0.01442, +0.01042 and +0.02032. The E128 deficit persists when both models rerun the entire decoder with BF16 linear products, including fresh routing on each model's activations. This indicates a difference in the learned weights. It does not isolate which layer or pass caused it.

**AdamW.** E128 improved at equal data on two seeds and at equal time on all three. The equal-time loss differences were −0.02368, −0.00646 and −0.02358. On E64 the three differences favored MXFP8 by 0.00815, 0.00313 and 0.00640. These comparisons hold the optimizer fixed within each pair. The faster AdamW runs use different absolute time budgets from Muon.

**Sensitivity to the last few batches.** As a supplemental check, remove each reference step in turn across all seeds and recompute the four-point mean. The equal-time E64 Muon loss difference ranges from −0.00887 to +0.01440. Omitting step 3,000 removes the apparent E64 win. E128 Muon stays positive at +0.00614 to +0.02378. With AdamW, E64 spans −0.00151 to +0.01387 and E128 stays negative at −0.02251 to −0.01212. These are sensitivity ranges, with the same three seeds reused in each estimate.

## Frozen endpoint test

The primary test uses native validation at exactly 3,000 updates. The upper one-sided bound on paired loss differences must be below the positive control margin. The lower bound on accuracy differences must exceed the negative control margin. Each margin is one sample standard deviation of the three MXFP8 endpoints, frozen before the corresponding NVFP4 runs. Accuracy bounds use percentage points.

| Model | Loss MX → NV | Accuracy % MX → NV | Loss upper / limit | Accuracy lower / limit | Both passed |
|---|---:|---:|---:|---:|---|
| E64 Muon | 0.85579 → 0.85811 | 73.748 → 73.718 | +0.03307 / 0.00211 | −0.948 / −0.067 | No |
| E128 Muon | 0.69812 → 0.70625 | 78.090 → 77.811 | +0.01500 / 0.00604 | −0.491 / −0.166 | No |
| E64 AdamW | 0.95960 → 0.96584 | 70.429 → 70.252 | +0.00878 / 0.00633 | −0.437 / −0.056 | No |
| E128 AdamW | 0.80638 → 0.79793 | 74.923 → 75.179 | +0.00407 / 0.00334 | −0.202 / −0.171 | No |

Three seeds give uncertain margins and bounds. A miss leaves parity unproven. All seeds use a single training order. A fixed training horizon can put models at different points in the corpus under a time budget. Independent shuffles would test whether these conclusions transfer across orders.

## Throughput, memory and gradients

Mean target rates use steps 101–3,000. Peak MiB and pre-clip gradient norms are maxima across the three runs in each format. Clipping reports the mean percentage of measured updates with gradient norm above one. The NV steps column includes the extra training at the final MXFP8 budget.

| Model | Targets/s MX → NV | Speed | NV steps | Peak MiB MX → NV | Clipped % MX → NV | Max norm MX → NV |
|---|---:|---:|---:|---:|---:|---:|
| E64 Muon | 282,058 → 305,410 | 1.083× | 3,235–3,249 | 1,983 → 1,921 | 28.3 → 30.1 | 3.10 → 3.29 |
| E128 Muon | 432,428 → 464,227 | 1.074× | 3,211–3,219 | 2,805 → 2,715 | 21.6 → 21.8 | 2.73 → 2.73 |
| E64 AdamW | 376,367 → 420,301 | 1.117× | 3,332–3,340 | 2,543 → 2,482 | 4.7 → 4.9 | 1.73 → 1.85 |
| E128 AdamW | 545,719 → 600,327 | 1.100× | 3,286–3,298 | 3,503 → 3,406 | 0.1 → 0.2 | 1.10 → 1.17 |

These runs measure sustained learning in sequence. Use the [interleaved tests](../muon/README.md) for speed qualification. During training, peak allocation includes resident token IDs and parameters of the second BF16 evaluation model. Together they occupy about 378 MiB for E64 and 599 MiB for E128. Graph allocations can vary with process and capture order. The runtime CSV includes the incremental allocation after warmup and time to build the training arm through update 12. Process caches affect setup. The initial BF16 evaluation and data load are outside that measurement.

## Matched recipe and checks

- [Four-block causal decoders](../README.md) with RMS prenorm, QK norm, FP32 RoPE tables, BF16 attention, tied embeddings and an H512 shared expert. E64 has 124M parameters, D1024, top-8 routing and 4,096 targets per update on GPU 1. E128 has 166M parameters, D768, top-4 routing and 8,192 targets on GPU 0. Both have H128 experts, 32,768 assignments per block and 512-token sequences. Both formats use the same cached Sinkhorn and wide quota schedules. The router pools tokens across each batch.
- Training uses each arm's precision for QKV, O, shared and routed SiTU in both directions. NVFP4 consumes current BF16 weight maxima published by the optimizer. Native evaluation uses the same arithmetic as training. The supplementary BF16 view copies the current model weights and runs a separate decoder. Both readouts use the same 16 held-out batches per model, with 65,536 targets on E64 and 131,072 on E128.
- Muon uses the [five-step CuTe solver](../muon/README.md) for both precision arms, separate gate and up matrices and per-head QKV. AdamW handles embeddings, norms and routing. A separate AdamW-only comparison uses the same initial model for each seed. Both use constant LR 0.0003, weight decay 0.1 and global clipping at 1.
- Fullgraph Inductor with outer CUDA Graph replay times training, clipping, optimizer and refresh after step 100. Each NVFP4 run evaluates at the actual time budgets from its paired MXFP8 run at steps 2,600 to 3,000 in increments of 100. Validation and logging are excluded. The largest relative timing mismatch across 60 comparisons was 0.029%. The study recorded 75,249 total training updates over 24 runs.
- All comparisons check initial weight hashes, initial common BF16 metrics, token hashes and hardware within pairs. All eight seed-711 histories reproduced the published first 524 training losses, accuracies and gradient norms exactly. Training histories, optimizer states and validation metrics remained finite. Both processes resumed after Dynamo's limit on fresh model specializations interrupted seed 712 of NVFP4 Muon. The trainer raises the limit locally to 32. Each completed run was retained. The interrupted run restarted from its seed.

## Reproduce

Run from the repository root in the HOME Torch 2.15.0+cu132 and CuTe DSL 4.9 environment with the original TinyStories byte array. The [trainer](../../../../../benchmarks/train_situ_h128_learning.py) checks the existing seed-711 reference runs, including the board UUID. A fresh run requires the same board mapping. The [audit](../../../../../benchmarks/report_situ_h128_learning.py) can regenerate the archive tables on CPU. Omit the directory argument for the checked-in results and omit `--verify-data` to check the recorded hashes without the local corpus.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_h128_learning "$out" --experts 128 &
first=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_h128_learning "$out" --experts 64
wait "$first"
python -m benchmarks.report_situ_h128_learning "$out" --verify-data
python -m pytest -q tests/test_situ_h128_learning.py
```
