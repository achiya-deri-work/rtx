# Packed optimizer qualification on the RTX 5090

## Replay of the 331M bidirectional encoder

The grouped NVFP4 expert writer in `rtx.optim` reproduced every recorded
training loss, accuracy and gradient norm for seed 742. The comparison
covered 1,500 updates per optimizer and precision. The check also covered
initialization, the train and validation token hashes, all bank peaks at
window boundaries and the absence of scale repairs. This checks recorded
training metrics. It does not establish equality of every model parameter.

| Optimizer | MXFP8 ms | NVFP4 ms | NVFP4 / MXFP8 | Slowest group | Original NVFP4 ms | Throughput retained |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 70.54 | 51.32 | 1.374× | 1.373× | 51.30 | 99.96% |
| Muon + AdamW | 73.32 | 54.04 | 1.357× | 1.355× | 54.02 | 99.95% |

The [replay](../benchmarks/packed_e128_replay.py) keeps the
[original trainer](nvfp4_goal/masked_e128/depth8/tuned/README.md),
including its dense updates, BF16 attention core, QK normalization,
rotary embeddings, per-layer schedules, masked byte data and clipping.
It swaps in the library's grouped expert update and publication code.
Only routed banks use the packed optimizer in this comparison. The 98%
throughput target cleared for that replacement. The general API comparison
below uses a different model implementation.

The eight-block D768 model has 128 experts of gated width 128, top-4
routing, shared width 512 and 64 sequences of length 512 per step.
After 12 warmup updates each of the 16 windows per arm averages 93
updates. The order was ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with
four seconds between groups. A is MXFP8 and B is NVFP4. The reference
board UUIDs are enforced. Phase medians below use the last update of
each window and can differ from wall time. For NVFP4, the 95th and
99th percentiles of window means were 51.50 and 51.53 ms for AdamW,
54.16 and 54.16 ms for Muon. With only 16 windows these describe
the observed spread. They do not estimate individual step tail latency.

| NVFP4 | Forward ms | Backward ms | Optimizer ms |
|---|---:|---:|---:|
| AdamW | 15.13 | 28.93 | 7.25 |
| Muon + AdamW | 14.49 | 27.66 | 11.81 |

## General API

The [public API](packed_training.md) binds all eligible weights. The
[synthetic benchmark](../benchmarks/packed_training_models.py) uses MXFP8
attention with a QK prologue and direct NVFP4 projections. It exercises
fullgraph compiled blocks, captured forward and backward, gradient
clipping, captured matrix updates and ordinary AdamW. Both directions
of the SiTU MLPs use NVFP4. All optimizer states retain FP32 precision.
These are throughput screens with finite endpoint checks. They cannot
substitute for the training replay above.

| Model | Tokens | Optimizer | Earlier NVFP4 ms | Current NVFP4 ms | Current update ms | Throughput vs earlier | Packed / dynamic NVFP4 | NVFP4 / MXFP8 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dense512 | 8,192 | AdamW | 7.31 | 7.01 | 0.62 | 1.042× | 1.005× | 1.262× |
| dense512 | 8,192 | Muon | 13.86 | 11.55 | 5.41 | 1.199× | 0.995× | 1.153× |
| dense1024 | 8,192 | AdamW | 15.31 | 15.45 | 1.89 | 0.991× | 1.023× | 1.403× |
| dense1024 | 8,192 | Muon | 31.73 | 29.82 | 16.83 | 1.064× | 1.004× | 1.196× |
| moe303 | 15,360 | AdamW | 44.32 | 46.96 | 6.43 | 0.944× | 0.998× | 1.044× |
| moe303 | 15,360 | Muon | 70.46 | 51.89 | 14.55 | 1.358× | 1.008× | 1.053× |
| e128 | 32,768 | AdamW | 59.59 | 60.15 | 7.03 | 0.991× | 1.044× | 1.212× |
| e128 | 32,768 | Muon | 82.72 | 67.30 | 14.58 | 1.229× | 1.039× | 1.188× |
| moe1b | 12,800 | AdamW | 98.65 | 99.41 | 21.50 | 0.992× | — | 1.022× |
| moe1b | 12,800 | Muon | 193.76 | 127.08 | 50.38 | 1.525× | — | 1.031× |

On 1B, Muon also improved MXFP8 from 201.51 to 131.05 ms. Nearly
the entire optimizer improvement is common to both formats. Only the
two AdamW dense cases cleared 1.25× for NVFP4 over MXFP8. The
general results do not justify switching every model to NVFP4.

The historical column uses the [earlier qualification](packed_training_qualification.md).
It compares separate runs. Changes include joined QKV projection and
tuning choices as well as the new solver. The paired comparison holds
the optimizer implementation fixed. It compares dynamic BF16 weights
and per-layer packing against optimizer-owned weights, including the
available tuning choices. The dynamic direct projection uses a fixed
schedule. Each timing window covers one full update using the same four
groups as the replay. The 1B model was measured alone to avoid carrying
two complete optimizer states. Its historical comparison is lower confidence.
The last column divides the separately measured packed MXFP8 time by
the packed NVFP4 time. It also changes the MLP recipe. The two
precisions were run independently, unlike the interleaved training
replay. The four initial NVFP4 model runs outside E128 used fixed
Gram schedules. E128 and the MXFP8 runs include the Gram search.
The search changes scheduling only and requires exact BF16 agreement.

The API runs with delayed scales are separate measurements. The initial
loss changed from 5.65462 to 5.65384. These results compare whole
recipes and do not establish equivalence between the fits.

| E128 | Standard update ms | Delayed update ms | Standard step ms | Delayed step ms |
|---|---:|---:|---:|---:|
| AdamW | 7.03 | 6.55 | 60.15 | 59.69 |
| Muon + AdamW | 14.58 | 14.39 | 67.30 | 66.56 |

On E128 the improvement over dynamic packing was consistent across
all four groups, 1.044–1.045× for AdamW and 1.038–1.041× for Muon.
On 303M, individual group ratios crossed 1.0 for both optimizers.
Treat the small differences there as inconclusive.

The larger effect comes from the symmetric Gram solver and grouping
independent projections. Prepacking on its own changed the NVFP4 step by
−0.5% to +4.4% in the paired comparisons. For 1B Muon the optimizer went
from 118.88 to 50.38 ms while forward and backward together moved from
74.45 to 75.74 ms. For 303M AdamW the earlier run was faster. Forward
plus backward went from 37.23 to 39.34 ms with almost unchanged update
time. The measurement cannot isolate which schedule or runtime effect
caused the difference.

The **98% throughput target remains open for the general API**.
Even the delayed runs reach only 86.0% (AdamW) and 81.2% (Muon) of
the corresponding archived NVFP4 throughput. On Muon the general
forward and backward cost 52.07 ms against 42.16 ms for the replay.
The optimizer gap is 2.58 ms. Separating the effect of the attention
core, residual and shared expert fusion, projection grouping and
optimizer boundaries requires matched component substitutions.
Do not attribute the entire gap to the attention core or to packing.

The symmetric Gram smoke tests cover all 12 orientations of H128/H256
and D512/D768/D1024 against the BF16 batched five-step reference. A
separate forced overflow test checks immediate repair, graph replay and
byte-exact re-publication from checkpoint with both optimizers. This
does not imply identical stochastic gradients from a fresh backward.

## Search quality

On E128 the fresh Gram search chose K32 for both gate/up and down.
After confirmation the product took 24.10 instead of 24.72 µs for
gate/up and 15.83 instead of 16.25 µs for down. The six variants
produced the same BF16 bits. The cold searches took about 10.5 s
together. Eight blocks and five iterations give a projected saving
of roughly 42 µs per step from this choice alone, or roughly
250,000 updates to amortize both searches on a cold machine. Most of
the speedup comes from changing the underlying solver. For short
runs use `opt.autotune_(forward, tune_gram=False)` or an existing cache.
The selector does not benchmark alternative learning rules.

## Reproduction

Run from the project root with the same local token file, GPU UUIDs and
Torch 2.15.0+cu132. Use a fresh output directory. The full replay verifies
the archived token hashes and trajectories before writing results.

```bash
out=$(mktemp -d)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$PWD"
for gpu in 0 1; do
    if [ "$gpu" = 0 ]; then opt=AdamW; else opt=Muon; fi
    export CUDA_VISIBLE_DEVICES=$gpu
    python -m benchmarks.packed_e128_replay "${opt,,}" "$out" --repeats 93
    run_model() {
        python -m benchmarks.packed_training_models "$out/models" --optimizer "$opt" "$@"
    }
    run_model --models dense512 dense1024 moe303 e128 --recipes nv
    run_model --models moe1b --recipes nv --single B
    run_model --models e128 --recipes nv --single B --delayed
    run_model --models dense512 dense1024 moe303 e128 moe1b --recipes mx --single B
done
python -m benchmarks.packed_gram_report "$out"
```

[Raw timing windows, schedules and phase measurements](packed_gram.json.gz)
