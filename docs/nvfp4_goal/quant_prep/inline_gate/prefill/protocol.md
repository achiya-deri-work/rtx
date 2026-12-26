# E128 inline prefill protocol

Use the [original E128 snapshots](../../../trained_inference/transfer/prefill/e128/protocol.md) and copies of the [short expert cache](../../../trained_inference/transfer/prefill/e128/short/README.md). Keep the original files untouched. The benchmark verifies training log, weights, initialization, validation stream, device and runtime before use. The two models have 165,584,904 parameters each. Both trained for 3,000 steps with seed 711. AdamW runs on HOME GPU 0 and Muon on GPU 1. Compare within a checkpoint.

Start the following once per GPU, setting `i` to 0 or 1 and supplying the snapshot, cache and output directories. Run from the repository root. Each process uses one idle RTX 5090.

```bash
set -e
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
opt=adamw
if ((i)); then opt=muon; fi
work=$(mktemp -d)
cp -r "$short/cache$i" "$work/cache"
args=("$opt" "$snapshots/$opt.pt" "$work/cache")
python -m benchmarks.prefill_inline_situ "${args[@]}" "$out/cold$i.json"
python -m benchmarks.prefill_inline_situ "${args[@]}" "$out/timing$i.json" --reload "$out/cold$i.json"
python -m benchmarks.prefill_inline_inputs "${args[@]}" "$out/timing$i.json" "$out/inputs$i.json"
```

After both finish and the two microbenchmark files below are present, run `python -m benchmarks.report_inline_prefill "$out"`. The [audit](../../../../../benchmarks/report_inline_prefill.py) checks both archived baselines, input and output digests, placement, timing orders and completeness before writing the CSVs.

## What is timed

- The [first two processes](../../../../../benchmarks/prefill_inline_situ.py) compare the unchanged NVFP4 search, the inline opt-in and packed MXFP8. Both NVFP4 arms enable shared-input tuning. Shared expert schedules must match. Only the routed plan and decision to share the input pack can differ. The controls use an identical FP32 router, QK normalization, RoPE, BF16 causal attention, embedding and tied head. The model has four blocks, D768, 128 routed H128 experts, top four and a shared expert. Each forward uses one routing pool across the batch.
- Warm the model in the order 1×512, 1×128, 2×512. The first two sizes have cached controls. The third has new searches for all formats. Setup and first calls can share compilation work. Restart Python and require the same schedules, eager hashes and observation journals. Independently compile each arm and shape in static fullgraph mode, then capture a CUDA Graph. Check graph output against compiled execution on changed inputs. Verify the packed MXFP8 expert controls against the training implementation. Compare every NVFP4 logit on 1,024 held-out windows, using prefixes for the shorter input. The 1,024-token case pairs two 512-token sequences.
- The [third process](../../../../../benchmarks/prefill_inline_inputs.py) additionally runs the BF16 reference and the [mixed policy](../../../trained_inference/transfer/prefill/e128/short/mixed/README.md) with final QKV and final shared and routed experts in packed MXFP8. The rest of the mixed model uses the warmed inline NVFP4 model. The BF16 reference uses Torch expert products. Each batch size cycles through 64 distinct validation batches, with indices starting at one, equally spaced over the validation set. Check each replay against the compiled output while the BF16 pool size matches the active batch. Compare the digests of all five graphs with those compiled outputs before and after timing.
- Each pair uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB, with four-second gaps and reversed labels on GPU 1. Each observation averages 16 forwards. Fixed timing repeats the first batch, with no copy inside the timer. Rotating timing uses four cohorts of 16 batches and includes a device input copy. Every cohort receives the full four-group comparison. Report median within-group latency ratios, then median over groups and cohorts. The weakest group and win count cover all 16 groups for a rotating comparison. Latency percentiles are over 16 observations per cohort, aggregated by median across cohorts. These are GPU graph measurements through logits, excluding host transfer, token sampling, KV-cache decode and setup.

## Joint plan search

In the initial comparison, reuse meant either computing the two inputs independently or switching to the existing short consumer of a common packed input. The inline candidate with independent preparation won all six cases. A subsequent [microbenchmark](../../../../../benchmarks/probe_inline_sharing.py) holds the two expert banks fixed at E128, D768, top four, H128 and shared H512. It supplies the assignments, varies BF16 inputs including all zeros, and verifies exact BF16 output against TMA after changing routing and combine weights. Screen nine schedules in randomized order with ten timing samples of 64 replays and four combined calls per graph. Each family winner enters a held-out paired comparison against the fastest independent route with four timing groups and a new input in each group.

The [joint model comparison](../../../../../benchmarks/prefill_shared_inline.py) retains each original routed and dense selection. It gives the sharing tuner a distinct cache key and three more candidates, keeping the independent option first. The four calls in a timing graph are normalized to one forward. Each shape has five trials. This comparison reuses the same validation set and all 64 rotating timing inputs. It checks exact logits against the independently prepared inline graph at every validation batch. It also compares digests after timing against the earlier rotating measurements. Control names in joint.csv are `separate` for independent inline, `prior` for the existing short-wide kernel with a shared pack and `mx` for the full packed MXFP8 model.

Keep the first-round caches. Use copies of them for the extra search. The first round represents the candidate set before joint scheduling. The archived measurements and their source digests stay fixed. The first two entry points restrict the candidate set to its two original sharing choices. The follow-up uses the full public search with your freshly generated references and corresponding first-round journals.

```bash
reverse=()
if ((i)); then reverse=(--reverse); fi
python -m benchmarks.probe_inline_sharing "$out/sharing$i.json" "${reverse[@]}"
cp -r "$work/cache" "$work/combined"
args=("$opt" "$snapshots/$opt.pt" "$work/combined")
python -m benchmarks.prefill_shared_inline "${args[@]}" --reference "$out" "$out/joint_cold$i.json"
python -m benchmarks.prefill_shared_inline "${args[@]}" --reference "$out" "$out/joint_timing$i.json" --reload "$out/joint_cold$i.json"
```

With both sets of results in the output directory, `python -m benchmarks.report_inline_reuse --root "$out" --old "$work0/cache" "$work1/cache" --new "$work0/combined" "$work1/combined"` checks the observation journal digests and extracts the 30 new measurements. Running the same command without flags uses the stored extracts. Run `python -m pytest -q tests/test_inline_prefill.py` to verify both scorecards.
