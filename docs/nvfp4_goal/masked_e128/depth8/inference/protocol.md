# Eight-block E128 inference protocol

## Checkpoint and workload

Replay the [331M tuned encoder](../tuned/README.md) on seed 742 through update 1,500, once per optimizer. Use the grouped optimizer writer and require all 1,500 training readings to match the original NVFP4 history. Fail on any packing violation or repair. Save the ordinary parameters and the 16 routed matrices reconstructed from the optimizer's FP32 masters and rounded to BF16. Check the original NVFP4 validation and common MXFP8 readout on the 78,848-target window and the separate 630,784-target window. Reload against the same device, initialization, data, version and recipe. Check the learned parameter digest and the tied embedding and readout.

Each optimizer run supplies one set of weights for all three inference formats. Frozen formats cover QKV, O, shared H512 and top-four routed H128 experts. The NVFP4 snapshot uses square expert weight scaling with a current outer scale. The training writer used directional delayed scales. The packed MXFP8 expert implementation is the benchmark comparator. The model keeps BF16 bidirectional attention, head width 64, RMS prenorm, QK RMSNorm, FP32 RoPE tables and the same router parameters throughout. The BF16 reference uses ordinary BF16 GEMMs and the same SiTU activation.

Use 1, 8, 16 and 64 sequences of 512 tokens. Sinkhorn runs five iterations per sequence. One price update and exact repair operate per group of 16 sequences or across the entire batch if it has fewer than 16. Each group sends the same number of assignments to every expert. At batches 1, 8, 16 and 64, each expert receives 16, 128, 256 and 1,024 real assignments in total. All formats use the learned gain and the stored bias minus two. The inference copy rejects gradients. Do not reinterpret causal or packed variable-length inputs as these fixed batches.

## Measurements

Use an empty tuning directory per board. Set the extensive policy with up to 64 trials and a 180-second soft budget per context. Enable inline SiTU and shared-input tuning. Time first calls separately from snapshot construction. Reopen the cache in a new process, require unchanged trial logs, winners, layer plans, resident tensor bytes and eager logit hashes. Tensor bytes exclude graph pools, workspace and the source model.

Compile each format and batch as a full static Inductor graph. Evaluate the same 1,024 sequences with 77 hidden bytes per sample in each case. Sum FP32 cross-entropy in FP64. Capture manually and verify logits against the compiled callable for 16 distinct batches before timing. Check the sequence of captured output hashes again after timing. The larger validation window checks checkpoint recovery only. Different batches reuse the same examples and are not independent observations.

Every timing sample includes the device copy of input IDs and the full encoder through logits. It averages 16 consecutive changing-input graph replays. Pair NVFP4 against each comparison format separately. Use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps and reverse assignment on GPU 1. Rotate case order. Report the median of four within-group speed ratios and p50, p95 and p99 across the 16 sample means per path. The upper percentiles have few independent observations.

## Reproduction

Use the [training setup](../tuned/README.md) and the matching per-board training schedule directory in `work`. Use one shared new directory in `out`. Run the following on each board with `i=0` for AdamW and `i=1` for Muon plus AdamW.

```bash
set -eu
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
python -P -m benchmarks.snapshot_deep_e128 "$i" "$work" "$out/net$i.pt"
python -P -m benchmarks.prefill_deep_e128 "$i" "$out" setup
python -P -m benchmarks.prefill_deep_e128 "$i" "$out" timing
```

Collect the two boards with `python -P -m benchmarks.report_deep_prefill --inputs "$out"`. Omit the arguments to rebuild the saved tables offline. Run `python -P -m pytest -q tests/test_e128_prefill.py tests/test_deep_prefill.py` to check the router and evidence. Keep model parameters and runtime caches local.

## Router setup comparison

The first checkpoint export attempt compared the 16-batch score to the separate 128-batch endpoint. The final exporter checks both splits independently. The original first-use report stored a tuple as a JSON list. The timed processes normalized the policy metadata through JSON before equality checking. This normalization is now part of the runner. The solver and tuning settings stayed fixed.

After the paired measurements, measure setup again using the same journals and weights. Rebuild independent graph state for each layer, reusing only compiled functions. The private control disables stage sharing. Require the same tuner records, plans, parameter bytes and eager logit digests at every shape. The original CUDA graph latency results precede this startup optimization.

```bash
python -P -m benchmarks.check_e128_stages "$i" "$out/stages$i.json"
order="private shared"
if [ "$i" = 1 ]; then order="shared private"; fi
for stage in $order; do
    python -P -m benchmarks.prefill_deep_e128 "$i" "$out" "$stage"
done
```

Run these checks before collecting the report. The isolated test uses batches 1 and 64, eight independent routers and a warmed compiler. GPU 0 uses private, shared, shared, private and GPU 1 reverses the conditions. Each configuration gets new routing graphs. The replay check compares changed inputs with direct calls. The full model uses one fresh process per configuration and board. These measurements estimate seconds saved per setup, with limited replication.
