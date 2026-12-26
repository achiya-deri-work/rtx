# Switching precision within the D512 masked-byte run

Use the [original data and recipe](../protocol.md). Each trajectory consumes the same 12,288,000 bytes and 1,848,000 masked training targets in the same order as its uninterrupted controls. All 1,500 updates count, including the first 12. The optimizer, learning rate, clipping and data order remain fixed. This experiment covers the 18.2M six-layer dense model with head width 64, SiTU H1280, RMS prenorm, QK RMSNorm, FP32 rotary tables and BF16 bidirectional SDPA.

## What crosses the boundary

We form a pair of compiled training graphs. The A graph runs QKV, O and both SiTU linears in MXFP8 in both passes. The B graph runs those linears in NVFP4 in both passes. At the chosen update the experiment clones the state of both, then copies A’s state into B and B’s state into A. Both continue through update 1,500. The experiment scores the two final parameter sets through both evaluators, restores each control and advances it to the next boundary. State copies happen outside graph replay.

- The graph owners retain their allocations. The experiment verifies parameter names, order, logical splits, shapes and dtypes before exchanging values. The copy includes BF16 parameters, FP32 masters, AdamW counters and both moments, Muon momentum if applicable and the global step. No reinitialization, rewarmup, repeated training samples or changes to logical head splits.
- Each graph keeps its own RNG position at the switch. This pairs stochastic NVFP4 backward with the draws in the uninterrupted NVFP4 run at the same absolute steps. Every crossover must finish at its destination control’s RNG state. Validation must leave RNG state intact.
- The histories of both restored controls must reproduce every archived training loss, accuracy and gradient norm and the original 16 native validation checkpoints. The final common MXFP8 readout must also reproduce the archived result. The grouped Muon implementation preserves the original arithmetic. Each optimizer runs on the same physical GPU as its archive.
- Every reported validation result uses its model’s final parameters. Cross-precision evaluation copies just those parameters, restores the original evaluator’s weights and verifies its original scores again. The second set of experiments reproduces all control results in both evaluation formats on both validation windows.

## Outcome measures

The original split holds the final 131,072 bytes of the training shard, 19,712 masked positions with mask seed 19873. A second disjoint evaluation uses the 1,048,576 bytes immediately preceding that window. It holds 157,696 masked positions with mask seed 19874. It does not overlap the training prefix. Both use 77 hidden targets per 512-byte sample. The second window is larger, but both windows come from one TinyStories shard. Their baseline losses differ. Compare changes within windows.

All differences are paired by optimizer, initialization and mask seed. Use loss in nats per hidden byte and accuracy as a fraction in the CSVs unless a column ends in `_pp`. The dashboard converts accuracy differences to percentage points. Lower loss and higher accuracy are better. There are three seeds, 741–743. The two readouts and validation windows share trained weights. They add checks, not independent training runs.

For a fixed tail length and fixed readout, `mm` and `nn` denote uninterrupted MXFP8 and NVFP4. `nm` denotes NVFP4 before the switch and MXFP8 afterwards. `mn` is the reverse. The average effect on loss of changing the prefix to NVFP4 is ((nm − mm) + (nn − mn)) / 2. The suffix effect is ((mn − mm) + (nn − nm)) / 2. Their sum is the uninterrupted loss difference. The interaction is nn − nm − mn + mm. These effects include the influence of the parameters and optimizer state accumulated during each phase.

A second table compares equal MXFP8 budgets. For a budget of b updates, use the MXFP8-first run with 1,500 − b updates in NVFP4 and the MXFP8-last run with b updates in MXFP8. Compare both through the same evaluator to isolate differences in learned weights. Native scores also change the final evaluation format. The precision schedules are diagnostics. An equal count of MXFP8 updates does not imply equal runtime. These runs carry extra controls and perform extra validation. They do not qualify a hybrid’s throughput.

## Reproduction

Use the [HOME environment](../../masked_e128/protocol.md) with the TinyStories shard and the [frozen D512 plans](../d512/plans.json). Run the following in separate shells on boards 0 and 1 with one new shared directory `b`. The early experiment was added after observing the late-switch results.

```bash
export CUDA_VISIBLE_DEVICES=$i CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
opt=adamw
if (( i )); then opt=muon; fi
python -P -m benchmarks.masked_precision_tail 512 "$opt" "$b"
python -P -m benchmarks.masked_precision_tail 512 "$opt" "$b/early" --early
```

After both boards finish, verify the records and regenerate the dashboard and CSVs. Omit `--root` to audit the archived results. Omit `--corpus` if the source shard is unavailable. The checker still validates control hashes but skips independent reconstruction of the additional window.

```bash
python -P -m benchmarks.report_masked_precision_tail --root "$b" --corpus training_data/tinystories-train-00000.byte_tokens.npy
python -P -m pytest -q tests/test_masked_precision_tail.py
```

[Training code](../../../../benchmarks/masked_precision_tail.py) · [Report code](../../../../benchmarks/report_masked_precision_tail.py) · [Dashboard template](../../../../benchmarks/plot_masked_precision_tail.html)
