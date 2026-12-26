# Corrected FP32 SiTU and wider H128 down stores

**The two changes together improved full forward on E36 and E64 in all 16 paired groups.** E36 at 7,680 local tokens clears the 1.35× forward target on GPU 1. GPU 0 still misses three groups. The primary median needs another 0.30 µs, and its weakest group needs about 1.5% more throughput. [Coverage](../coverage.csv) stays at 21/30. The E128 results disagreed across cards. Keep the earlier streaming plan for that row.

## Full layer

[GPU 0](freg0.json) · [GPU 1](freg1.json) · [Medians and tails](../scorecard.csv) · [Cold tuning](ftune0.json)

These are registered dynamic square-weight NVFP4 SiTU expert training graphs on two HOME RTX 5090s, Torch 2.15.0+cu132, CuTe DSL 4.9. Slots are assignments per expert. F and B use the same plan. The NVFP4 control has the same [current bank maxima](../bank_scales/README.md) and the [streaming hint](../retention/README.md) on E64 and E128. Only the gate and the down projection schedule change. MXFP8 includes both weight packs and all six GEMMs. All arms include fixed-route scatter and FP32 weighted combine. The router, shared path and optimizer are outside these timings.

| E × slots | Tokens / k / D | GPU | F vs prior NV | F+B vs prior NV | F vs MX | B vs MX | F+B vs MX | F groups ≥1.35× |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 36 × 1280 | 7680 / 6 / 768 | 0 | 1.0147 | 1.0058 | 1.3453 | 1.6609 | 1.5552 | 1/4 |
| 36 × 1280 | 7680 / 6 / 768 | 1 | 1.0217 | 1.0108 | 1.3807 | 1.7109 | 1.6035 | 4/4 |
| 64 × 512 | 4096 / 8 / 1024 | 0 | 1.0133 | 1.0053 | 1.2313 | 1.8211 | 1.5978 | 0/4 |
| 64 × 512 | 4096 / 8 / 1024 | 1 | 1.0180 | 1.0025 | 1.2435 | 1.8470 | 1.6176 | 0/4 |
| 128 × 256 | 8192 / 4 / 768 | 0 | 0.9950 | 0.9962 | 1.1254 | 1.9192 | 1.5796 | 0/4 |
| 128 × 256 | 8192 / 4 / 768 | 1 | 1.0188 | 1.0048 | 1.1311 | 1.9815 | 1.6192 | 0/4 |

Each pair uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps, 16 observations per arm averaging 12 training replays each. The ratios are inverse medians of group candidate/control time ratios. GPU 1 reversed capture order and comparison order. Raw groups inside `incumbent` call the previous NVFP4 implementation `mx`. Top-level groups use full MXFP8. Output, dX, both weight gradients, route gradients and CUDA random state matched the previous NVFP4 graph exactly for three changed draws on each comparison. Backward is unchanged and small timing changes there reflect measurement variation.

## Arithmetic

The [gate](../../../rtx/kernels/situ_eden.py) computes the same FP32 expression and keeps BF16 preactivations, the original 4/6 hidden quantizer and separate derivatives. The two corrected operations only occur in the forward gate.

* For up divided by 25, form q by rounding up times the FP32 representation of 1/25. Compute the signed residual 25q − up with one fused multiply-add and subtract the residual times the reciprocal from q with another. The residual sign preserves negative zero. Infinite inputs retain the signed estimate.
* For x = 1 + exp(−gate), get a reciprocal estimate q for x times 2⁻¹⁶. This keeps the estimator's input and finite result normal over the full domain. Round q times 2⁻¹⁶ to b. Compute 1 − bx with one FMA. Multiply this residual by 2⁻¹⁶ and apply a final FMA using q and b. Use zero when x is positive infinity. An initial prototype used b in the last multiplication. That failed in five warps near the largest FP32 denominators. Keep q in the last multiplication to avoid losing precision in the subnormal range.

[GPU 0](fmath0.json) and [GPU 1](fmath1.json) used the [exhaustive device check](../../../benchmarks/check_situ_reciprocal.py). Each compared output bits against PTX round-to-nearest division over all 4,278,190,082 signed non-NaN FP32 inputs and against round-to-nearest reciprocal over 1,073,741,825 positive FP32 denominators from 1 through infinity. No mismatch in either check. This verifies the two scalar operations on these devices and compiler stack. It does not establish a guarantee on other architectures or a new learning result.

## Stores and scheduling

The [grouped K128 down projection](../../../rtx/kernels/pingpong.py) uses three shared input stages instead of four. One 18 KiB stage pays for the additional 16 KiB of BF16 output buffers. Two math groups retain ordered MMA, each with two disjoint 64 × 64 output slots. Store acquisition waits for the previous read before reuse, and each issuer drains at exit. The earlier [store ownership notes](../projection_stores/store-map.md) describe this synchronization.

[Static SM120 instruction counts](code.json) on the actual E36 geometry show 35 → 3 gate call sites, 16 → 8 grouped 3D TMA stores, unchanged register counts of 72 per gate thread and 168 per down thread, and no local loads or stores. These are binary counts. The savings depend on which instructions execute and how memory accesses overlap.

The experimental [tuner](../../../rtx/autotune/situ_experts.py) compares `gate="fma"` and `wide_down=True` independently and as a pair on eligible dynamic square-weight training plans. It prioritizes the pair for larger expanded inputs with at least 512 slots per expert. It preserves existing IDs outside this new search space. Three eight-trial searches on GPU 0 selected the pair at E36 and E64, and the existing down-first streaming load at E128. All 24 trials passed. Cache hits reproduced the choices with no new trials and the original RNG state. First-hit scores are eager graph measurements, separate from the compiled timings above.

## Alternatives screened

* The [original gate arithmetic screen](gmath0.json) and [reverse check](gmproof.json) varied scale-pair encoding, FP4 decode and vector multiplication. The original and paired-scale PTX differed, but isolated E36 training gate times tied.
* [Earlier independent reads in the weighted combine](gissue0.json) tied for four BF16 values per lane. Eight values slowed E36 with warm data.
* [Store depth and width](dsweep0.json), [single-stage cooperative alternatives](dcoop1.json), and full-layer comparisons on [GPU 0](dlay0.json) and [GPU 1](dlay1.json) showed a smaller effect from stores alone. [Panel and bank combinations on GPU 0](djoint0.json) and [GPU 1](djoint1.json) showed no consistent reason to reduce E36 panels from 384 to 256.
* [GPU 0](gblend0.json) and [GPU 1](gblend1.json) tested the combined gate and store prototype. These screens predate registration. For E64 and E128 they used block maxima without streaming. Only the registered comparisons enter the scorecard.

## Regression checks

The combined GPU run stopped after 179 passes at the one-trial ConstrainedMoE output-gradient test. Its five numerical comparisons had zero relative error. The two confirmation batches measured 83.80 and 79.91 µs, with 4.74% split drift above the 3% stationarity limit. The tuner rejected that timing. The full expert test file passed all 90 cases on rerun with the same limit. The scorecard tests passed all 13 cases separately. Rebuilding the binaries reproduced the instruction counts, register counts and stack sizes in the archived report.

## Reproduction

Run from the checkout on idle SM120 devices. In a scratch copy, first undo the [later scatter changes](../joint_scatter/before_joint.patch). The [source patch](before_fma.patch) restores the six earlier runtime files for historical audits in a scratch copy. Do not apply it for these measurements.

```bash
out=$(mktemp -d)
for gpu in 0 1; do
    flags=()
    if [ "$gpu" = 1 ]; then flags+=(--reverse); fi
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.check_situ_reciprocal "$out/fmath$gpu.json"
    CUDA_VISIBLE_DEVICES=$gpu python -m benchmarks.probe_situ_static_finish "$out/freg$gpu.json" 1 6 3 --selection fma "${flags[@]}"
done
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_partner_tile "$out/ftune0.json" 1 6 3 --first-hit
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.report_situ_fma_code "$out/binaries" --build > "$out/code.json"
python -m benchmarks.score_nvfp4_goal
```
