# D512 O at 4K · where would prepacking help?

**Moving W alone to the optimizer cannot close this measured forward gap.** The activation pack is the larger opportunity. With X already available, the attention producer could spend about 0.44–0.61 µs extra at the median and still reach the projection target. With both X and W available the combined allowance rises to 1.38–1.69 µs. These estimates exclude the cost of supplying the packs.

## Fullgraph training replays

The first row measures the complete operation. It misses 1.35× forward and clears 1.20× backward. The three other rows are counterfactuals. Each uses exactly the same 4/6 codes and current scales as the first row but produces one or both outside the timed interval. All rows pay for both dynamic MXFP8 inputs. The three partial rows cannot qualify the goal.

| Prepared outside timing | NVFP4 F µs, GPUs 0 / 1 | F vs MXFP8 | B vs MXFP8 | F+B vs MXFP8 | Remaining producer budget µs |
|---|---:|---:|---:|---:|---:|
| Nothing | 8.163 / 7.681 | 1.231 / 1.289× | 1.438 / 1.459× | 1.390 / 1.414× | −0.721 / −0.349 |
| W | 8.197 / 7.753 | 1.238 / 1.279× | 1.441 / 1.455× | 1.391 / 1.404× | −0.670 / −0.410 |
| X | 6.996 / 6.787 | 1.435 / 1.472× | 1.406 / 1.461× | 1.411 / 1.458× | +0.443 / +0.613 |
| X and W | 6.056 / 5.629 | 1.660 / 1.752× | 1.406 / 1.465× | 1.454 / 1.526× | +1.383 / +1.686 |

[GPU 0](supplya0.json) · [GPU 1](supplya1.json) · [Control selection](../README.md) · [Prior trace](../../trace/README.md)

Each budget is the median of MXFP8 forward divided by 1.35 minus NVFP4 forward within each of four groups. The tightest X-only group allowed just 0.175 µs. X contains eight times as many elements as W. Supplying W leaves a large X launch. Supplying both eliminates the launch and the dependent wait. These savings interact. Adding the two isolated savings would understate the measured joint opportunity.

The compiler retained BF16 X and W for stochastic backward. All NVFP4 graphs produced identical output, dX, dW and RNG progression at seeds 711–714, including a fresh draw after timing. The independent FP32 screen gave relative L2 about 12.3%, 13.0% and 13.0% respectively for NVFP4 and about 3.8% for each MXFP8 tensor. It is a random projection test. The [trained encoder loss comparison](../../../../masked_penalty.md) measures learning separately.

Each graph contains one forward or backward. Each sample averages 12 paired forward and backward graph replays. Four groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps, reversing on GPU 1. Each slot rotates the four pairings. Latency uses pooled medians. Ratios use the reciprocal of the median within-group NVFP4 to MXFP8 time ratio. The same backward kernel runs in all NVFP4 cases. Timing differences in that direction do not reflect a change in work.

## Fresh kernel screens

Each cell gives the best control and best candidate median in µs. The two controls use the same two-stage 4×2 math layout with different stripes. Each sample has 16 graph replays of eight identical pack and GEMM calls. These screens reuse buffers and omit the separate graph boundary of the training measurement. Each member has 24 retained samples in randomized order after four warmup rounds.

| Change | GPU 0 | GPU 1 |
|---|---:|---:|
| 16 math warps, 4×4 or 8×2 by board | [6.144 → 6.416](warp44b0.json) | [5.888 → 6.176](warp82a1.json) |
| Eight math warps, 2×4 | — | [5.888 → 5.904](warp24b1.json) |
| One full 16-element scale group per lane, 128 or 256-bit loads | [6.144 → 6.104](widec0.json) | [5.888 → 5.888](widec1.json) |
| Single tile with dependency wait moved to the producer | [6.144 → 6.063](issueb0.json) | [5.888 → 5.864](issueb1.json) |
| Contiguous K128 panels, three wait placements | [6.144 → 6.158](panelb0.json) | [5.888 → 5.904](panelr1.json) |
| Pre-swizzled bulk copies of one, two or four panels | [6.144 → 7.184](bulkr0.json) | [5.888 → 6.920](bulkb1.json) |

All retained candidates matched BF16 outputs and scale bytes on six draws. The regular and panel variants also checked packed data bytes in logical order. The bulk layout used the shared-memory swizzle in global memory and checked scales and output only. The first bulk probe stalled because it had 384 participants for a 256-thread consumer. That worker was stopped. The recorded versions use 256 threads. Four N warps required changing the N permutation to pair adjacent N8 fragments within each warp.

**Decision.** Keep the old two-stage candidates. The best observed wait change saved 0.081 and 0.024 µs in screening, too small for the forward shortfall. Adding every variant to first-hit search has no demonstrated benefit. Test a real attention producer only with the cost of writing the packed activation included, preserving the BF16 attention output for backward. The current bidirectional model uses PyTorch SDPA, so such a path would need a producer with an accessible epilogue. A fair comparison must also let the MXFP8 path exploit the same boundary and include any change to the attention core. Public dispatch and the fresh scorecard are unchanged.

## Reproduction

Use the [study environment](../../../../masked_e128/protocol.md) on idle SM120 boards. Check out the recorded sources in a workspace with a new temporary directory. The loader probes use temporary copies of the kernels.

```bash
set -e
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
study=docs/nvfp4_goal/projection_direct/transfer/pipeline/supply
for kind in issue panel bulk; do
    mkdir "$out/$kind"
    base=pingpong
    if [ "$kind" = bulk ]; then base=projection_resident; fi
    cp "rtx/kernels/$base.py" "$out/$kind/$kind.py"
    cp rtx/kernels/eden_projection.py "$out/$kind/${kind}pack.py"
    patch -p0 -d "$out/$kind" < "$study/$kind.patch"
done
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    opts=()
    if [ "$i" = 1 ]; then opts=(--reverse); fi
    python -P -m benchmarks.probe_projection_supply "$out/supply$i.json" "${opts[@]}"
    python -P -m benchmarks.probe_projection_warps "$out/warp$i.json" "$((4+4*i))" "$((4-2*i))"
    python -P -m benchmarks.probe_projection_wide_pack "$out/wide$i.json"
    for kind in issue panel bulk; do
        PYTHONPATH="$PWD:$out/$kind" timeout 55s python -P -m benchmarks.probe_projection_loader "$kind" "$out/$kind$i.json"
    done
done
python -P -m benchmarks.probe_projection_warps "$out/warp24.json" 2 4
python -P -m pytest -q tests/test_projection_supply.py tests/test_projection_pipeline.py
```
