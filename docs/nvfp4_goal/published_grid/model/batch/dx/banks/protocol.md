# Sharing the SiTU input during training

[32K decoder control](../README.md) · [Related inference study](../../../../../trained_inference/transfer/prefill/banks/protocol.md)

Both branches receive the same normalized tokens. The routed branch scatters one packed token to each selected expert. The shared branch needs those same values in token order, with its own scale layout. A logical transpose cannot express that duplication. This experiment changes how we produce the two layouts. All arms use NVFP4, with the same precision and weight updates.

| Variant | Input reduction | Shared input payload |
|---|---|---|
| Original | Each branch reads all tokens to compute peaks | Separate packing kernel |
| peaks | Both branches use the same row peaks | Separate packing kernel |
| codes | Both branches use the same row peaks | Routed scatter also writes the shared operand from registers |

Use the same E64 top-8 D1024 and E128 top-4 D768 H128 models and GPUs as the 32K control. At 4,096, 8,192, 16,384 and 32,768 tokens compare every prepared byte including scales. Repeat after changing token contents and assignments and after timing. Measure preparation alone with fixed assignments and optimizer-supplied routed weight summaries. Include the shared weight reductions. Interleave each pair in four groups of eight samples separated by four seconds. Each sample averages 16 CUDA graph replays. The second GPU reverses the labels. Report original time divided by candidate time.

Select the largest median group speedup at 32K. If this exceeds one, run a fresh compiled decoder comparison against the original NVFP4 implementation. Keep the same router in both arms. Check the training history against the archived run, plus equality of optimizer state, rounding RNG, and validation between arms at steps 12, 140, 268, 396 and 524. Measure 512 updates per arm with 32 updates per sample. Measure the individual phases separately. A faster preparation result alone cannot establish a training improvement.

## Reproduction

Run from the repository root with the original data, environment and GPU assignment. Use GPU 0 for E128 and GPU 1 for E64. Set OUT to the same fresh directory for both runs.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=0
E=128
dir="$OUT/run$CUDA_VISIBLE_DEVICES"
mkdir -p "$dir"
python -m pytest -q tests/test_situ_bank_peaks.py tests/test_situ_published_grid.py tests/test_situ_published_model.py
python -m benchmarks.compare_situ_h128_banks "$E" screen "$dir/screen.json"
mode=$(python -c 'import json,sys; s=json.load(open(sys.argv[1])); m=s["winner"]; print(m if s["speed"]["32768"][m]>1 else "skip")' "$dir/screen.json")
if test "$mode" != skip; then
    python -m benchmarks.compare_situ_h128_banks "$E" "$mode" "$dir/step.json"
fi
python -m benchmarks.report_situ_h128_banks "$OUT" --shards "$CUDA_VISIBLE_DEVICES"
```

Run `python -m benchmarks.report_situ_h128_banks "$OUT"` after both runs for the combined tables.

## E128 follow-ups

For the new precision comparison, keep the original MXFP8 control. Select the reviewed output projection schedule and shared input packing on NVFP4. Require all recorded training observations in each format to match its original control. The separate overlap probe uses the original schedules with synthetic inputs and checks the outputs and nine gradients in each format before timing.

```bash
export CUDA_VISIBLE_DEVICES=0
dir="$OUT/run0"
python -m benchmarks.compare_situ_h128_attention 128 packed "$dir/precision.json" --align-head --dx-panel 128 --graph-cast --token-stripe --share-input codes
python -m benchmarks.probe_situ_h128_overlap 128 "$dir/pilot.json"
python -m benchmarks.report_situ_h128_banks "$OUT"
```

## E128 replay boundaries

Run the same 32K precision comparison on GPU 0 with the original block timer and additional CUDA events bracketing each replay. Allocate the events and drain earlier work before measuring wall time. Measure 16 blocks of 32 updates per format after 12 warmup steps. Retain the original interleaving, weights, batches and schedules. Check both histories against the corresponding archived training records.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_h128_gaps "$OUT/run0/gaps"
python -m benchmarks.report_situ_h128_banks "$OUT"
```

The graph includes forward, cross entropy, accuracy, backward, gradient clipping and the full optimizer. The gap between two consecutive graph replays includes device copies for the three returned scalars, input staging, event overhead and any GPU wait for the next launch. The outer GPU timer includes those gaps and the first and last copies. The wall timer also includes restoring and saving RNG state, collecting the 32 metric triples and the accompanying synchronization. Validation, printing and the four-second pauses between groups are outside all three timers. There are 31 within-block gaps per block. Phase timings use a separate capture with internal events and synchronization after each step. Compare ratios within that capture.
