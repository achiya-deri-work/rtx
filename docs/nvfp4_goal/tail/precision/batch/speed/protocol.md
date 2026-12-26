# Measuring the NVFP4 training speedup

Measure the ratio of MXFP8 to NVFP4 update time within the same architecture, update size, optimizer, device and training stream. Use 1.30× as the full-step target. Count a pass only when all four group ratios reach it. Report both HOME 5090s individually. Original 8K timings and validation splits are in the [batch study](../README.md).

## Workloads

- The original 16-layer decoder uses width 512, intermediate 1280, heads of width 64 and sequences of 512 bytes. Compare 8,192, 16,384 and 32,768 targets per step with Muon. Also measure fused AdamW at 8,192.
- A wider control uses eight layers, width 1024, intermediate 2560 and the same head and sequence widths. Compare the two optimizers at 16,384 targets.
- Each pair starts with identical weights, tied BF16 embeddings and LM head, two-standard-deviation truncation, depth-scaled residual initialization, RMS prenorm, QK norm, FP32 interleaved rotary tables and BF16 causal SDPA. Both SiTU projections and both attention projections use the indicated format in forward and backward. The NVFP4 recipe retains 4/6 and the SiTU rotation. The softmax, attention products, loss and optimizer are common work.
- The Muon arm uses five Newton–Schulz iterations, Nesterov momentum and AdamW-matched learning rates, with independent Q/K/V heads, separate gate and up matrices, and AdamW on the remaining weights. Preserve the first strided Gram calculation and per-matrix Frobenius normalization. Batch the independent D64 norms and FP32 additions. Both optimizers use FP32 masters, global clipping to 1 and BF16 weight refresh.

## Timing and checks

Search four QKV, four O and three SiTU schedules per precision on the first block and reuse across blocks. Time captured forward plus input and parameter gradients with fixed inputs, weights and upstream gradients. Require the same random stream as candidate zero and relative L2 error at most 0.005 for each returned tensor. Report six samples of twelve replays per candidate. Warm the model, compile prenorm with Inductor and use a CuTe QK normalization and RoPE kernel in both arms. Its backward computes the inverse rotation, RMS gradient, affine partials and packed QKV gradient. Preserve the BF16 boundary before FP32 rotation. Keep stochastic rounding outside compiler transformations. Check loss, gradient cosine, relative gradient error and random state against eager execution before timing. Reinitializing the rounding stream after this check keeps the first real update intact.

Use real contiguous TinyStories examples. Warm up five updates, then time 48 fresh updates per arm at peak learning rate 0.0003. Each sample averages three updates. Include staging the device-resident token batch, metrics, backward, clipping, optimizer, refresh and recording the metrics on device. Exclude compilation, tuning, validation, disk I/O and host synchronization between samples. Time complete captured steps with CUDA events in the order ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. A is MXFP8 on GPU 0 and NVFP4 on GPU 1. Save and restore each arm's CUDA RNG between samples. Check device exclusivity at group boundaries and record clocks, temperature, power and allocation. p95 and p99 describe 16 three-step means per arm. Peak allocation counts the incremental model footprint during warmup and capture. The separate eager comparison may need more memory. Both models reside on one device.

Report the median of four ratios of within-group medians. Use an additional ten updates to check the instrumented graph against the ordinary one, including metrics, parameters, optimizer state and CUDA RNG. Report the final eight samples per phase. Phase medians exclude token staging and metric collection and need not sum to the measured step median.

The separate D512 training runs keep the [original study's](../README.md) 150-step warmup, 1,500 total steps, data, checkpoint cadence for evaluation, 65,536 validation targets and original native and BF16 readout implementations. Both readouts reference the live trainable parameters. Match the starting scores and terminal random stream. Report throughput for steps 201–1,500 excluding evaluation, plus the mean of the last five held-out scores. These runs assess learning under the faster path. They do not qualify other shapes.

## Reproduction

Use the original TinyStories file and Torch build on an otherwise idle board. Choose GPU 0 or 1 and use a fresh output directory. Run from the repository root.

```bash
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
i=$CUDA_VISIBLE_DEVICES
seed=$((713+i))
order=()
if [[ $i = 1 ]]; then order=(--reverse); fi
measure_training() {
    local name=$1
    shift
    python -m benchmarks.profile_tail_fast "$out/$name-$i.json" --seed "$seed" \
        --compile fused --profile --tune "${order[@]}" "$@"
}
measure_training d512-m32 --batch 64 --fast-heads
measure_training d512-m8 --batch 16 --fast-heads
measure_training d1024-m16 --shape 1024 2560 8 64 --batch 32 --fast-heads
measure_training d1024-a16 --shape 1024 2560 8 64 --batch 32 --optimizer adamw
measure_training d512-m16 --batch 32 --fast-heads
measure_training d512-a8 --batch 16 --optimizer adamw
for mode in mx nv; do
    python -m benchmarks.train_tail_fast "$out/training/$mode-$i.json" "$mode" --seed "$seed"
done
python -m benchmarks.report_tail_fast "$out"
```

After the initial width-1024 Muon result, extend the same workload to 32,768 targets with `measure_training d1024-m32 --shape 1024 2560 8 64 --batch 64 --fast-heads`. This is a follow-up at a larger batch. A pass there leaves the 16,384-target result unchanged.

## Follow-up checks

On GPU 1 compare two independent follow-ups against the original JSON for each measured case. The Muon solver trial loads the selected layer schedules. The sustained trial repeats the search with the same budget, then measures 16 samples of 32 consecutive full steps (512 per precision plus five warmup steps). Its single readout on eight held-out batches is a short training check, with constant peak LR from step one. Do not use those scores to claim convergence.

```bash
for case in d512-m8 d1024-m16 d1024-m32; do
    python -m benchmarks.profile_tail_lt "$out/$case-1.json" "$out/lt/$case-1.json"
done
for case in d1024-a16 d1024-m32; do
    python -m benchmarks.sustain_tail_fast "$out/$case-1.json" "$out/sustained/$case-1.json"
done
```

The cuBLASLt trial tunes zero-workspace batched products per logical shape. It permits separate residual and output pointers and retains the transposed first Gram reduction order. Require agreement with Torch for individual products, exact BF16 directions on ten changing inputs per shape, and a 1.5% improvement in direction time to use a candidate. Fall back per shape. Check all 53 score triples, the CUDA random stream, full model, masters and optimizer state after update 53 and the additional ten instrumented updates. An unmatched run cannot publish a result. The two implementations use the same five polynomial iterations.

On GPU 0 use the saved D512 training records to test the solver through all 1,500 updates with the original warmup. Compare the final weight and RNG digests and all 31 readouts, including training statistics and activation diagnostics, excluding timing.

```bash
for mode in nv mx; do
    python -m benchmarks.train_tail_lt "$out/training/$mode-0.json" "$out/lt_training/$mode-0.json"
done
python -m benchmarks.report_tail_fast "$out"
```

## Full-model compilation follow-up

Run `python -m benchmarks.profile_tail_fullgraph "$out/d512-m8-1.json" "$out/compiled/d512-m8-1.json"` on GPU 1 and substitute `d1024-m32-0` on GPU 0. The driver loads the selected layer schedules and compiles the decoder, loss and accuracy as one full graph, including AOTAutograd for backward. It captures optimizer and clipping operations in the full-step CUDA Graph. It omits the extra phase recapture because resetting the compiler between arms invalidates the first arm's compiled Python entry point.

The Torch 2.15 build emitted 48 random tensors in D512 forward and 48 unused draws in backward when the NVFP4 rounding tensors had no dependency on upstream gradients. The generator offset advanced from 972 to 1,868 instead of 1,420. The benchmark-local joint pass checks the exact size and order of the three draws per block and assigns them to backward. This relies on private compiler metadata. No global configuration change persists. Both the single-update eager comparison and the 53-update comparison to the partially compiled arm require matching CUDA RNG state. The single-update gradient check tolerates differences in reduction order and does not establish identical long training trajectories.

Use `python -m benchmarks.profile_tail_compiled_lt "$out/compiled/d512-m8-1.json" "$out/compiled_lt/d512-m8-1.json"` to test the two changes together. Substitute `d1024-m32-0` for the wider workload on GPU 0. The driver requires identical score triples, final state and CUDA RNG to the original fullgraph run before saving a result. The only change to the fullgraph driver between runs was a [diagnostic print cleanup](screens/history_fullgraph.diff).
