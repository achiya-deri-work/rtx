# Dense transfer of selective gradient packing

[Findings](README.md) · [Interactive results](index.html) · [Training code](../../../benchmarks/train_dense_selective_dx.py) · [CuTe policy](../../../benchmarks/selective_dx.py) · [Audit](../../../benchmarks/report_dense_selective_dx.py)

## Question

The [E32 result](../masked_e32/activation_dw/README.md) suggested a cheap way to reduce the validation loss from NVFP4. Change the representation of the gradient entering Q, K and O when calculating the derivative sent to the previous operation. Keep the weight-gradient packer fixed. Test whether this transfers to two dense encoders and three additional seeds. The comparison also includes the [broader dY change](../projection_dy/protocol.md).

## Four policies

For Y = X Wᵀ, the incoming gradient G contributes to dX = G W and dW = Gᵀ X. Each product groups 16 elements of G along its own reduction dimension. The groupings therefore differ between products.

| Archive key | Forward and SiTU | G packed for dX | G packed for dW |
|---|---|---|---|
| mx | MXFP8 | MXFP8 | MXFP8 |
| nv | NVFP4 | Standard | Standard |
| dy | NVFP4 | Two choices at QKV and O | Two choices at QKV and O |
| dx | NVFP4 | Two choices at QK and O, standard at V | Standard |

The two-choice rule compares mapping the group maximum to 6 and to 4. It selects the E2M1 vector closest in direction before scale rounding and retains the original MS-EDEN scale correction. The selective CuTe specialization branches at CTA granularity on the 128-channel tile index in the fused QKV output. It uses the standard token-axis branch for dW. This adds no kernel launch. V retains its payload and local scale rules. QKV shares a floating-point outer factor, so the decoded V operand can still change. The two experimental policies differ in both V coverage and dW packing. Their contrast cannot estimate either effect alone.

[GPU checks](../../../tests/test_selective_dx.py) compare both widths on O and QKV with zero groups and rows. They check the expected E2M1 payload and unrounded scales by region, maxima, final dW bytes and partner operands, with and without prepared sources. They use the native and broad packers as the two references. The training harness checks that all projection sites use the expected path, with fresh sources at D512 and prepared sources at D1024. The site counters include warmup and capture calls.

## Pairing

Retain the [dense model recipes](../masked_dense/joint_rotation/protocol.md). D512 has 6 blocks and H1280 SiTU. D1024 has 8 blocks and H2560 SiTU. Both use 64-wide heads, bidirectional BF16 attention, FP32 rotary tables, RMS prenorm, QK RMSNorm, no sink, two-sigma truncated initialization and depth-scaled residual projections. The MXFP8 and NVFP4 labels describe QKV, O and SiTU linears in both directions. Use the original optimizer settings, including separate logical 64-row QKV heads for Muon. Other parameters retain their original treatment.

Each trajectory trains for 1,500 updates on the same ordered 12,288,000 TinyStories byte positions, with 16 sequences of 512 per step and 77 masked targets per sequence. Seed 741 checks reproducibility. The primary comparison uses 744, 745 and 746, which vary initialization and training masks. Both models and optimizers reuse each seed and the corpus. Treat observations across architectures or optimizers as dependent. The primary window was previously used for E32. There is no independent-corpus test.

Each worker keeps four fullgraph compiled CUDA graphs per width. Before reusing a graph, reset weights, FP32 masters, optimizer state, schedule, RNG and training cursor. Check the first twelve updates and RNG after reset against the captured trajectory. For seed 741, match all 1,500 training records of all three prior policies, five validation checkpoints and the earlier extra readout against the archived runs. Require matching initial loss and accuracy among NVFP4 policies, differing first gradient norms and identical NVFP4 random streams at evaluation. Check finite state and verify that a common MXFP8 readout restores the native scores. The control is the same learned weight set evaluated through MXFP8. It helps separate the effect of training from the effect of the final forward precision.

## Metrics

- Primary loss uses 256 held-out batches and 315,392 hidden bytes with corruption seed 19875. These immediately precede the previous 128 batches with 157,696 targets and seed 19874. The original last 16 batches with 19,712 targets and seed 19873 supply checkpoints at updates 12, 384, 756, 1,128 and 1,500. The late metric averages the last two checks.
- Report means across fresh seeds, per-seed changes, paired sample standard deviations and the range of means with one seed removed. Negative loss changes favor the trial. Three seeds do not establish equivalence. The global pre-clip norm for each step measures magnitude on a trajectory that can diverge after step one. Only the separate [matched-state diagnostics](../masked_e32/periods/README.md) isolate the direction of an update.
- After 12 startup updates, time 16 intervals per policy of 93 consecutive updates each. For each pair use ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups, reversing by seed and board. Include the optimizer and training metric readback. Exclude graph setup, evaluation and gaps. For each group divide the control median by the trial median. Use the reciprocal median of inverse ratios over 12 groups. Phase events sample the final step of each interval. The per-seed percentiles summarize interval averages. Only the first graph setup measures incremental allocated memory alongside other resident graphs. Leave setup fields empty for reused seeds and use the seed 741 measurements in the summary.

## Reproduce

Use the [HOME environment](../masked_e32/gradients/protocol.md#reproduce) with PyTorch 2.15.0+cu132, CuTe DSL 4.9 and the existing plans. Set `out` to a fresh shared directory. Use one worker per idle RTX 5090, with board 0 for adamw and board 1 for muon.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="$board" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.train_dense_selective_dx "$opt" "$out"
```

Run the audit after both workers finish. Omit `--root` for the checked-in archive. Omit `--corpus` to verify the archive without the local data file.

```bash
python -P -m benchmarks.report_dense_selective_dx --root "$out" \
  --corpus training_data/tinystories-train-00000.byte_tokens.npy
python -P -m pytest -q tests/test_selective_dx.py tests/test_dense_selective_dx_archive.py
```
