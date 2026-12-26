# E32 projection gradient protocol

[Analysis](README.md) · [Dashboard](index.html) · [Earlier MXFP8 derivative switches](../projections/README.md)

## Scope

The six-block bidirectional E32 uses width 512, eight 64-channel heads, RMS prenorm, QK RMSNorm, FP32 rotary tables and a BF16 attention core. Each block has a shared SiTU expert of width 512 and 32 routed experts of width 128 with four active. Sinkhorn runs per sequence. Quotas and repair use the whole batch. All runs use the [same model and optimizer settings](../stack/README.md). The two recipes are AdamW and Muon on hidden matrices with AdamW elsewhere.

Every update uses 16 sequences of 512 TinyStories bytes, with 77 hidden targets per sequence. We match initialization, examples and masks within each optimizer and seed. Seeds 741–743 run for 1,500 updates each. Training checks all NVFP4 variants for the same first forward metrics and different first gradient norms, aligned RNG states at all five checks and finite final optimizer state. We require exact reproduction of the [three prior controls](../projections/README.md) on all 27,000 training records, checkpoint scores, both final evaluations and terminal RNG hashes.

The primary loss is nats per hidden byte on 128 held-out batches with 157,696 targets. We repeat this readout with learned weights loaded into the MXFP8 model. The smaller 16-batch window uses 19,712 targets at updates 12, 384, 756, 1,128 and 1,500. The late score averages its final two checks. This changes examples and checkpoint averaging together. Negative loss changes favor the trial. Three seeds and repeated use of the windows limit generalization.

## Gradient packer

For a projection Y = X Wᵀ, dY is the incoming gradient. We encode it along channels for dX = dY W and along tokens for dW = dYᵀ X. The [CuTe variant](../../../../benchmarks/e32_selective_dy.py) replaces only the NVFP4 dY producer in a scoped benchmark. It keeps the same paired GEMMs, partner operands, stochastic scale rounding and forward arithmetic. It requires no extra kernel or global transpose.

The two-choice rule considers a peak magnitude of 6 or 4 per group of 16. It selects the E2M1 payload q with the higher squared cosine to the incoming group g, then uses the MS-EDEN scale ‖g‖² / (g · q). The third choice adds 5.25. These are numerical policies and remain outside the performance tuner.

| Key | Policy |
|---|---|
| mx | Full MXFP8 projection and SiTU control |
| nv | Standard NVFP4 |
| dy | Two choices for Q, K, V and O |
| o | Two choices for O |
| qk | Two choices for Q and K |
| qko | Two choices for Q, K and O |
| qko_dx | Same sites as qko, dX only |
| qko_dw | Same sites as qko, dW only |
| qko_three | Three choices for Q, K and O |

A 32 × 128 tile lies entirely inside Q, K or V. QK-only selection keeps the standard V payload and initial scales. All three share one outer factor per orientation. The replay checks V codes and counts changes to decoded V caused by that factor.

## Timing and memory

The [training harness](../../../../benchmarks/train_e32_selective_dy.py) runs on two RTX 5090s with AdamW on GPU 0 and Muon on GPU 1. Compare policies within the same optimizer. The first seed builds compiled CUDA Graphs, subsequent seeds reuse storage. Peak allocated memory is the incremental peak at first setup while other arms can be resident.

After 12 startup updates each pair follows `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four-second gaps and the archived order reversal by seed and board. Each letter spans 93 updates. Wall times include the optimizer and metric readback and exclude setup, validation and gaps. Events time phases on the final update of each span. We take group medians and pair the 12 groups per optimizer. Reported p95 and p99 refer to group medians. [Groups](groups.csv) · [Paired comparisons](pairs.csv)

## Identical-state products

A separate [untimed replay](../../../../benchmarks/trace_e32_selective_dy.py) captures the tensors and random draws used in each QKV and O backward at updates 16, 64, 384, 756, 1,128 and 1,500. It checks the entire NVFP4 training history through each sample and the final validation. Each native dW must equal the trained parameter gradient bit for bit. Every variant uses identical packed partner data and scales.

The reference multiplies the recorded BF16 operands in FP32. In dX the partner is W. In dW it is X. We decode one or both operands and repeat the FP32 product. Kernel error compares the actual NVFP4 product to the reference. Kernel versus decoded includes accumulation and BF16 output rounding. Errors from the different experiments need not add.

For Muon we round each candidate dW to BF16 and hold the global clip factor and previous momentum fixed. We reconstruct Nesterov with momentum 0.95, round its input to BF16 and run five Newton–Schulz iterations in FP32. Q, K and V use separate 64 × 512 matrices per head and O uses one 512 × 512 matrix. This isolates local sensitivity. It excludes feedback through other layers, changes to clipping, weight decay and the actual solver's rounding. The [earlier replay](../v_weight/README.md) also measures actual master updates.

We pool squared errors and reference energies over six blocks before taking a relative L2 norm. The early median covers six seed and step combinations and the late median covers twelve. Layers are repeated observations within a seed. [All states](operand_states.csv) · [Medians and maxima](operands.csv)

## Reproduction

Run from the repository root in the qualified environment. Rebuilding the tables needs the archived controls. The corpus option independently verifies the additional validation bytes and mask. Omit it if the local corpus is unavailable.

```bash
python -P -m benchmarks.report_e32_selective_dy --corpus training_data/tinystories-train-00000.byte_tokens.npy
python -P -m benchmarks.report_selective_operands
python -P -m pytest -q tests/test_e32_selective_dy.py tests/test_selective_dy_archive.py
```

For a fresh measurement use an empty output directory. Both boards write to the same directory. Board 0 runs AdamW and board 1 runs Muon. Both reports accept `--root` pointing to the new directory.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
output=$(mktemp -d)
for board in 0 1; do
    export CUDA_VISIBLE_DEVICES="$board"
    python -P -m benchmarks.train_e32_selective_dy "$board" "$output"
    python -P -m benchmarks.trace_e32_selective_dy "$board" "$output"
done
python -P -m benchmarks.report_e32_selective_dy --root "$output"
python -P -m benchmarks.report_selective_operands --root "$output"
```
