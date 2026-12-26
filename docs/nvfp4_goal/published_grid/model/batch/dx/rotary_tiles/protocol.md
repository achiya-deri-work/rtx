# QK packing and router projection controls

Use the [SiTU gradient reuse setup](../share_dy/protocol.md) and the same deterministic environment and input corpus. The 32K runs use HOME GPU 1 with reversed precision order and the original full-width panel. The 64K runs use HOME GPU 0 with the 64-channel panel and retuned projections. Keep the two 5090s separate when interpreting differences. All commands run at the repo root.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
OUT=$(mktemp -d)
ROOT=docs/nvfp4_goal/published_grid/model/batch/dx
for gpu in 1 0
do
    export CUDA_VISIBLE_DEVICES=$gpu
    if [ "$gpu" = 1 ]; then
        size=32
        ref=new32
        config=(--reverse --qk-tiles 2)
    else
        size=64
        ref=new128
        config=(--half-panel --tall --projections "$ROOT/banks/scale/profile" --qk-tiles 4)
    fi
    tokens=$((size*1024))
    python -m benchmarks.probe_situ_rotary_tiles "$OUT/pack$size.json" --tokens "$tokens"
    python -m benchmarks.probe_situ_rotary_training "$ROOT/share_dy/$ref.json" "$OUT/live$gpu.json"
    python -m benchmarks.probe_situ_rotary_tiles "$OUT/sweep$gpu.json" --tokens "$tokens" --sweep
    python -m benchmarks.compare_situ_h128_scale "$OUT/tiles$size.json" --tokens "$tokens" --wide-repair --share-dy "${config[@]}"
    python -m benchmarks.compare_situ_h128_scale "$OUT/router$size.json" --tokens "$tokens" --wide-repair --share-dy "${config[@]}" --bf16-router
done
python -m benchmarks.report_situ_rotary_tiles "$OUT"
python -m pytest -q tests/test_situ_h128_rotary.py tests/test_situ_share_dy.py tests/test_situ_h128_scale.py tests/test_situ_h128_front.py
```

## Packing measurements

The QK kernel maps a CTA to one head and T adjacent groups of 16 tokens. It visits eight sets of these tokens at the same stride as the original kernel. It rounds the same gradients to BF16 and prepares both MS-EDEN orientations with FP32 correction. Each CTA uses 128T threads and 4T KiB of shared storage. The per-lane affine gradient sums keep the same order and destination. The transpose uses two CTA barriers per visit, with separate high bank bits for adjacent groups. Adjacent lanes emit consecutive eight-byte groups to the same dW channel. Each pair of warps produces one partial maximum.

The probes include QK, V and peak reduction. Stochastic scale rounding and GEMMs are outside the probes. Each candidate receives 12 measured averages of 24 graph replays after two warmups, reversing order each round. Each replay uses the same input in a given measurement. The training probe replays the recorded NVFP4 schedule through update 268 with the SiTU casts retained, verifies all 268 triplets, and collects QKV projection and incoming gradients from each block during graph replay. Only measurements and zero fractions are saved. The probe lists layers in backward execution order.

Plans in the training records give the number of tiles per CTA and whether to use the zero-safe reciprocal. The synthetic probes also exercise vector stores of the FP32 partial sums, unroll factors and traversal stripes. The initial two-field synthetic screen used the scalar, single-iteration, unstriped defaults. The stress case zeros half the QKV rows, every third channel in one norm, and one quarter of gradient rows. Data-dependent timings reflect this particular input distribution.

## Whole-model measurements

The runs reuse the [existing block timing protocol](../share_dy/protocol.md). The tiled comparisons use the original FP32 router. All 524 training triplets and five validation checks in each format have to match the prior run. The BF16 router comparison uses the same tiling in each control and changes the router projection in both formats. This comparison checks initial weights, training and validation tokens, optimizer and schedules. Training histories may now differ. A 524-step single-seed run can detect gross regressions but cannot establish quality equivalence.
