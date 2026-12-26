# Early gradient experiment on D512

[Results](README.md) · [Switching gradients](../../../../../../benchmarks/early_gradient_window.py) · [Single-pass follow-up](../../../../../../benchmarks/train_output_window.py) · [Audit](../../../../../../benchmarks/report_gradient_window.py)

Use the [D512 transfer controls](../README.md) on HOME RTX 5090 GPU 0 for AdamW and GPU 1 for Muon plus AdamW. Each seed fixes the same 1,500 updates of 16 sequences of 512 positions, 77 masked targets per sequence. The six-layer model keeps RMS prenorm, QK RMSNorm, FP32 RoPE and BF16 bidirectional attention. It uses the parallel SiTU schedule, grouped per-head Muon where applicable, gradient clipping at 1, and the original AdamW settings.

## Dynamic selection

For each optimizer and seed 751–753, run the original NVFP4 graph through update 12. Verify the original initialization, batches including masks, training loss, accuracy, pre-clip norms, holdout, optimizer settings and scheduled graph transformations. Save the parameters, master weights, AdamW moments, Muon momentum where applicable, step counters and CUDA RNG. Restore this state for each intervention on updates 13–160.

The diagnostic graph evaluates each QKV, O and SiTU layer twice at the same local inputs and weights. It forwards only the NVFP4 output. Both local backward functions receive the same upstream gradient. A device mask selects which derivative each tensor receives. A SiTU derivative from the MXFP8 path includes its locally recomputed preactivations. This comparison changes the complete local derivative rule. It cannot separate operand rounding from the derivative evaluation point. The QK and V weight gradients occupy separate rows of a shared parameter. Each change applies in all six blocks.

The all-NVFP4 mask must reproduce every archived training reading through step 160, including on a repeat after changing masks. Every run verifies the same step-13 forward readings, finite training and optimizer state, final RNG position, and identical data. Unit tests compare the captured outputs, dX, each dW and RNG progression to independent kernels with two changed inputs and all masks, including zero rows. The diagnostic runtime is excluded from the throughput results.

## Timed follow-up

Use the MXFP8 partial dX operator on the output projection alone. Keep a single NVFP4 forward, the NVFP4 dW kernel and its original rounding draws. Both treatments start from the NVFP4 state at step 12. The implementation keeps the original two-direction NVFP4 pack even though dX now uses MXFP8. This leaves a possible optimization.

At step 160 the single-pass training history must exactly match the corresponding masked diagnostic, including gradient norms. Copy the entire state into a separate standard graph for the short treatment. Check matching held-out scores at the handoff and the same loss and accuracy at the next forward. One arm switches back for updates 161–1,500 and the other continues with MXFP8 O dX. Both controls must reproduce their original complete histories and both final readouts. All CUDA draws in the mixed runs end at the original NVFP4 RNG position.

Each pair follows ABBABAAB, BAABABBA, BAABABBA, ABBABAAB or the complement, interleaved with other arms. Each group has four samples per arm with a four-second gap between groups. The first group covers four windows of 37 updates. The next two cover 112, 112, 112 and 111 updates each. The fourth covers 112, 112, 111 and 111. The short and long arms share the first group's actual updates and times. They are paired observations. Timed regions include optimizer and training metric readout. Setup, the initial 12 updates, state transfer, validation and pauses are outside the timings.

The main ratio is the inverse median of 12 within-group candidate-to-MXFP8 wall latency ratios across three seeds. The goal requires at least 1.25× on both wall and GPU clocks in each group. The window table includes every measured sample once. The total ratios also available in the seed table weight each sample by its number of updates and retain host delays. Peak setup allocation measures the incremental high water mark of building that graph alongside others. The short arm uses a second standard graph after the handoff.

Checkpoints through training use 19,712 hidden targets. The final native and common MXFP8 evaluations use the separate 315,392-target window defined in the parent study. The same seeds informed the choice of O dX and its follow-up. These are exploratory comparisons. Each seed counts once per optimizer.

## Reproduce

Run from the repository root in the parent study's environment. The follow-up reads the archived diagnostic records and requires an exact replay of the selected intervention through update 160. The report checks the diagnostic hashes against the resulting training records.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES=$i
    opt=adamw
    if [ "$i" = 1 ]; then opt=muon; fi
    python -P -m benchmarks.early_gradient_window "$opt" "$out"
    for seed in 751 752 753; do
        cmp "$out/$opt$seed.json" "docs/nvfp4_goal/masked_dense/joint_rotation/transfer/window/$opt$seed.json"
    done
    python -P -m benchmarks.train_output_window "$opt" "$out/follow"
done
python -P -m benchmarks.report_gradient_window "$out"
python -P -m pytest -q tests/test_early_gradient_window.py
```
