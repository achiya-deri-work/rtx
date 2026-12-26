# Restart and evaluation precision for packed NVFP4 training

[Independent replication](../holdout/README.md) confirmed the primary result on three new seeds. The final-block switch missed both Muon limits on the adjacent validation split.

[Interactive comparison](index.html) · [All scores](scores.csv) · [Endpoint bounds](summary.csv) · [Training clocks](timing.csv) · [Restart checks](restart.csv) · [Protocol](protocol.md)

**With NVFP4 training unchanged, evaluating only the fourth and final block in MXFP8 passed both endpoint limits on Muon and AdamW.** That switch improved loss and accuracy on all 30 checkpoint comparisons and retained 49.8% of the full readout loss improvement on Muon and 49.4% on AdamW. The full MXFP8 readout gave the lowest mean loss for both optimizers. The three seeds are the independent units here.

The final block is worth testing on additional orders and deeper models. Its Muon accuracy bound cleared the limit by just 0.0053 percentage points. The all-expert readout missed the same limit by 0.0003 points, despite a slightly better mean loss. The evidence does not establish that one of these two placements is better. Throughput below covers training only. None of the evaluation alternatives changed the training precision or established an inference speedup.

## Equal-token evaluation

Each optimizer used three seeds. All 18,000 checked training records and 180 native validation scores matched their [delayed-scale references](../learning/README.md) exactly. No normal update needed repair. This is an implementation replay on the same trajectories. The four alternate readouts use the same weights, including BF16 rounding of the routed FP32 masters. The independent evaluation model consumes extra memory outside training.

The mean columns average the five held-out scores from steps 2,600–3,000 within each seed, then average seeds. The last three columns use only step 3,000. They show the one-sided 95% paired upper bound on excess loss in nats per byte and lower bound on accuracy change in percentage points relative to the model trained and evaluated in MXFP8. AdamW requires less than +0.01708 loss and more than −0.4799 points. Muon requires less than +0.00966 and more than −0.2942. With three seeds and multiple readouts these screens are exploratory.

| Optimizer | MXFP8 at evaluation | Mean loss | Mean accuracy | Loss upper | Accuracy lower | Both limits |
|---|---|---:|---:|---:|---:|---|
| AdamW | None | 0.621417 | 80.256% | +0.00748 | -0.1803 | Pass |
| AdamW | Both families | 0.619533 | 80.308% | +0.00579 | -0.1362 | Pass |
| AdamW | QKV and O | 0.620393 | 80.279% | +0.00663 | -0.1553 | Pass |
| AdamW | All experts | 0.620544 | 80.282% | +0.00664 | -0.1414 | Pass |
| AdamW | Final block | 0.620486 | 80.281% | +0.00671 | -0.1486 | Pass |
| Muon | None | 0.584824 | 81.331% | +0.01031 | -0.3368 | Miss |
| Muon | Both families | 0.582220 | 81.408% | +0.00791 | -0.2282 | Pass |
| Muon | QKV and O | 0.583535 | 81.370% | +0.00937 | -0.3115 | Miss |
| Muon | All experts | 0.583487 | 81.369% | +0.00910 | -0.2945 | Miss |
| Muon | Final block | 0.583527 | 81.366% | +0.00913 | -0.2889 | Pass |

“Experts” includes the shared branch. “Final block” switches both attention projections and the shared and routed experts in block four only. “Both families” switches them throughout the model. Later blocks see any change in the earlier hidden states and routing. These are end-to-end comparisons of readout policy.

## Training throughput

All eight interleaved groups cleared 1.30× full MXFP8 with a synchronous range check on every packed update. Training time includes routing, attention, experts, optimizer, graph replay and metric readback. Each observation averages 100 updates. The table uses paired group ratios of medians and rates from the mean wall time. Setup, checkpointing, validation, logging and three four-second gaps are excluded. Both trainers use the same fused routing, BF16 attention and fixed-token training stream. QKV, O, shared and routed experts use the respective format in both directions.

| Optimizer and HOME 5090 | MXFP8 targets/s | Packed targets/s | Median ratio | Weakest group |
|---|---:|---:|---:|---:|
| AdamW · GPU 0 | 928,442 | 1,276,965 | 1.3754× | 1.3746× |
| Muon · GPU 1 | 877,249 | 1,187,552 | 1.3546× | 1.3507× |

The comparison used seed 711 on a four-block, 165.6M decoder with width 768, 128 routed H128 experts, top four and a shared H512 branch. Each step has 64 sequences of 512 byte targets. These results describe complete updates at 32K tokens. They cannot establish a separate forward or backward speedup, or reliably measure the small cost of the guard against the [earlier session](../model/README.md).

## Checkpoint and recovery

The [checked optimizer](../../../../../benchmarks/situ_packed_state.py) stores the FP32 masters, moments or momentum, fixed rates, step counters, buffers, active and pending scales, training history, RNG states, and data cursor. The eight scalar-backed expert leaves carry gradient edges. Ordinary state-dict export and import raise an error on that bank. The checkpoint omits derived packed weights. Restore validates the supplied file digest, model, run metadata, names, shapes, dtypes, step counters and scales. It copies into warmed graph addresses, then reconstructs the BF16 model values and the two directional NVFP4 layouts. Save and restore are synchronous.

| Optimizer | Checkpoint GB | Save s | Restore s | GB compared at each boundary |
|---|---:|---:|---:|---:|
| AdamW | 1.988 | 5.57 | 1.37 | 2.187 |
| Muon | 1.327 | 4.07 | 0.93 | 1.526 |

Each optimizer has one measured save and restore from a local temporary file. These observations include hashing and validation. Both jobs shared the host and storage. The [restart test](../../../../../benchmarks/check_situ_packed_restart.py) uses an independently warmed graph in the same process. The two graphs agreed byte for byte on model values, optimizer tensors, CUDA RNG and packed layouts at step 100, again at 101 and at 108. The restored graph continued through 3,000. A wrong digest and a changed seed were rejected.

Before restoring, the test shrank all eight pending maxima 100-fold on the second model. Both optimizers flagged all eight banks. The implementation reads one 128-byte flag buffer after each replay. For each flagged bank it rounds the updated master to BF16, computes the current peak, divides it by 768 and regenerates both operand layouts before reuse. All layouts matched a repeat pack. The following update remained finite and needed no repairs. This covers the /4 upper range. It does not detect every form of underflow or nonfinite optimizer state. The recovery routine rejects nonfinite rounded weights.

This fixed-recipe experiment uses one microbatch per update. It leaves cross-process and cross-version resume, gradient accumulation, skipped updates and asynchronous checkpointing unqualified. The driver discards its temporary checkpoint after testing. The [raw records](restart.csv) retain the sizes, file hashes, checks and timings.

## Reproduction

Use the [original devices, corpus and environment](../../method.md) with the archived [delayed-scale reference](../learning/README.md). The [driver](../../../../../benchmarks/train_situ_packed_restart.py) records source signatures and compares every update and validation step. The [audit](../../../../../benchmarks/report_situ_packed_restart.py) regenerates the summary from the six JSON records.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.train_situ_packed_restart adamw "$out" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.train_situ_packed_restart muon "$out" &
muon=$!
wait "$adam" && wait "$muon" || exit 1
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_packed_restart "$out"
```
