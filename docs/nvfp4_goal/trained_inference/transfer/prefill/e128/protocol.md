# E128 trained prefill protocol

Use the FP32-router controls from the [32K router comparison](../../../../published_grid/model/batch/dx/rotary_tiles/learning/protocol.md). Replay seed 711 on the same GPU. Require the same data, initialization, 3,000 training observations and final native validation. Keep weights outside the repository. Each optimizer supplies one checkpoint, so compare formats within each row.

Prepare one frozen model for each of NVFP4, MXFP8 and BF16. Change QKV, O and the routed and shared SiTU products together. Use one balanced pool per batch. Keep the FP32 router, paired QK normalization, rotary tables, BF16 causal attention and tied head in common. The BF16 reference uses Torch batched expert products. The MXFP8 shared expert uses prepacked weights. Reuse the selected routed and dense kernels when isolating the optional NVFP4 input sharing decision.

Time preparation and first calls separately. Reload the tuning journal in a new process and verify eager hashes and plans. Capture independent static fullgraph executions with CUDA Graphs and check two inputs against compiled outputs. Score the same 1,024 held-out windows at every shape, using the first 128 targets of each window for short inputs. Pool size can change routing, so compare within a shape. Measure prefill on GPU-resident tokens, excluding host transfer, sampling and KV caching.

Use four groups in the order ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. Reverse labels on GPU 1. Each observation averages 16 complete graph replays. Report the median of four within-group ratios. The controls use separate timings against NVFP4.

Use the training environment from the linked protocol. Run one shell for each GPU, with i=0 for AdamW and i=1 for Muon. Use an empty work directory with space for each snapshot and its tuning cache.

```bash
export CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
opt=adamw
if [ "$i" = 1 ]; then opt=muon; fi
python -m benchmarks.snapshot_e128_prefill "$opt" "$work/$opt.pt"
python -m benchmarks.prefill_e128 "$opt" "$work/$opt.pt" "$work/cache$i" "$work/setup$i.json"
python -m benchmarks.prefill_e128 "$opt" "$work/$opt.pt" "$work/cache$i" "$work/timing$i.json" --reload "$work/setup$i.json"
```

Require successful completion of the final MXFP8 check against the dynamic
training implementation on each GPU. The check runs after measurement to
keep the oracle's allocations and compilation outside the prefill test.
Then run the audit on both logs together.

```bash
python -m benchmarks.report_e128_prefill --root "$work" --caches "$work/cache0" "$work/cache1"
```

The two tuning directories are optional when reproducing the latency
and quality summaries. Generating the per-family trial table requires
both original journals. Preparation time applies once per model and
repeats on each row. First calls proceed in decreasing order of token
count and may reuse kernel builds from earlier calls. The trial table
counts candidates evaluated, including rejected or failed measurements
recorded by the tuner. Compile times sum the recorded trial fields.
