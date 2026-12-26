# Seed reuse at 8K tokens in one routed layer

[Group ratios and microseconds](timing.csv) · [GPU 0](inline0.json) · [GPU 1](inline1.json) · [Driver](../../../../../../benchmarks/compare_situ_partner_tiles.py)

The [decoder's seed rewrite](../../../model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/README.md) also works on the individual E128 SiTU layer at 8,192 tokens. It leaves the original sign draws intact and reconstructs the random values at their original indices in the two paired packing kernels. The input is BF16, D768, with four H128 experts per token and 256 slots per expert. Both weight orientations use the current 16×16 square 4/6 grid. Both controls and the change use the five-iteration CuTe Muon solver.

| HOME RTX 5090 | F / full MXFP8 | B / full MXFP8 | F+B / full MXFP8 | Update / full MXFP8 | B / previous NVFP4 | Update / previous NVFP4 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1.294× | 2.052× | 1.742× | 1.182× | 1.038× | 1.0032× |
| 1 | 1.308× | 2.093× | 1.773× | 1.189× | 1.019× | 1.0037× |

All eight groups improved in backward and over the whole expert update. All eight still missed 1.35× forward. Removing 12,058,624 bytes of logical uniform writes did not reduce the 588.13 MiB incremental capture peak. The rest of the decoder, routing and validation are outside these measurements. This rewrite was already present in the latest full-model NVFP4 measurements.

The original and changed NVFP4 arms produced equal outputs, gradients, model weights, optimizer state, norms and RNG states on three changing updates. The paired comparison also checked final state. The [parent protocol](../README.md) describes the interleaving. Compare the paired numbers with the original NVFP4 control in the same file. The shorter screens explore multiple options without a paired holdout.

The two tile screens tested other adjoints, X and Z packing, dY traversal and splitting dX into 128-channel panels. None justified a schedule change. Preparing a whole 32-bit FP4 word before decoding it for grid selection had mixed results. For example, weight-only word packing moved median forward from 147.32 to 145.35 µs in the GPU 0 Muon screen and 150.33 to 151.39 µs in the GPU 1 AdamW screen. Keep ordinary stores and packing.

## Reproduction

Use the [parent environment](../README.md). Select the matching GPU for each index.

```sh
out=$(mktemp -d)
mkdir "$out/screens"
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  rev=""
  opt=cute
  choices="normal-narrow normal-large normal-dx split-inline now-inline"
  if [ "$i" = 1 ]; then
    rev=--reverse
    opt=adamw
    choices="normal-stripe normal-parallel normal-wide normal-paired normal-panel"
  fi
  python -m benchmarks.compare_situ_partner_tiles "$out/screens/tiles$i.json" cute normal-inline $choices $rev
  python -m benchmarks.compare_situ_partner_tiles "$out/inline$i.json" cute normal-inline relax-inline down_release-inline down-inline split_cold-inline cold-inline --pair normal-inline $rev
  python -m benchmarks.compare_situ_partner_tiles "$out/screens/word$i.json" "$opt" normal-inline word-inline both-inline bothpair-inline wordpair-inline scatter-inline scatterpair-inline $rev
done
python -m benchmarks.report_situ_bank_priority "$out"
python -m pytest -q tests/test_situ_pack_word.py tests/test_situ_partner_rng.py tests/test_situ_pack_policy.py
```
