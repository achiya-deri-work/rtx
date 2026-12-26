# D512 parallel SiTU backward

At 8,192 local tokens, **1.2570× MXFP8 with Muon and 1.3587× with AdamW**. Both passed the 1.25× full-update target in all 12 paired groups per optimizer. The weakest Muon group was 1.25330×. This qualifies the six-block D512 H1280 bidirectional encoder on the two HOME RTX 5090s. The margin with Muon is small.

| Optimizer and seed | MXFP8 ms | NVFP4 ms | Paired speed | Minimum group |
|---|---:|---:|---:|---:|
| [AdamW 741](adamw741.json) | 6.454 | 4.747 | 1.35874× | 1.35825× |
| [AdamW 742](adamw742.json) | 6.462 | 4.756 | 1.35890× | 1.35875× |
| [AdamW 743](adamw743.json) | 6.464 | 4.757 | 1.35829× | 1.35729× |
| [Muon 741](muon741.json) | 8.150 | 6.483 | 1.25780× | 1.25737× |
| [Muon 742](muon742.json) | 8.144 | 6.488 | 1.25568× | 1.25330× |
| [Muon 743](muon743.json) | 8.153 | 6.487 | 1.25700× | 1.25493× |

The [scorecard](../../../bidi_targets.csv) includes phase timings and tails. Windows include the optimizer, clipping and metric readback. Each arm ran 12 warmup updates and 16 timed windows of 93 updates. Every pair had four interleaved groups with four-second gaps. Validation, compilation and the gaps are excluded. Speed uses paired groups. The table reports pooled wall medians separately. AdamW ran on GPU 0 and grouped Muon plus AdamW on GPU 1. Incremental peak allocations during setup were 1,169–1,305 MiB for MXFP8 and 1,148–1,152 MiB for NVFP4 under AdamW, and 1,022–1,153 versus 997–1,001 MiB under Muon. Allocation order affects these numbers.

The [registered schedule](plans.json) uses the original 16 × 512 masked-byte inputs, QK RMSNorm, FP32 rotary tables, BF16 attention and the same optimizer recipes. Both precisions reproduced all 1,500 training readings per seed, including gradient norms, and every archived validation measurement including common evaluation. This preserves the [fixed-token quality gap](../../../masked_penalty.md). Only backward execution changed relative to [zero-aware packing](../zero_guard/README.md). No split-K, packet RNG or experimental reciprocal is used in qualification.

## How the overlap works

A SiTU weight gradient is independent of the input gradient once their operands are packed. In the [SiTU implementation](../../../../../rtx/experimental_situ_eden.py), the caller stream produces the operands and owns both outputs. A side stream waits for packing and starts dW. The caller runs the other product and joins before returning. The second pair follows the same pattern after the derivative and scale packing. Partial gradients retain the ordinary path. Serial remains the default. Warm the selected plan on the capture stream before graph capture.

The down dW matrix is 512 × 1280. A 64 × 128 output tile launches 80 blocks on 170 SMs. Gate/up dW is 2560 × 512. The same tile launches 160 blocks, leaving little space for a second product. Switching it to 128 × 128 launches 80 blocks, with the same K128 accumulation order. Tile size and stream placement interact.

A [separate trace](overtrace1.json) held those tiles fixed and changed only the stream schedule. Across six blocks and 12 Muon updates the two kernels [overlapped in all 72 calls](spans.csv) for each pair. The mean span from first start to last finish fell from 34.21 to 26.07 µs for down and from 46.11 to 34.27 µs for gate/up. Together the two spans shrank by about 120 µs per update. These intervals exclude the SiTU derivative and do not imply a matching end-to-end reduction.

The [32-trial search](searchpar1.json) selected exactly the qualified SiTU plan on GPU 1. Trial 10 measured 257.01 µs for serial SiTU forward plus backward. Trial 11 measured 244.51 µs with down overlap. Trial 12 measured 234.66 µs with both pairs and the larger gate/up tile. The second lookup ran zero trials. These timings are isolated training replays. The model measurements above use a frozen schedule. The tuner exposes both orders and serial independently per pair, with a combined proposal named `overlap_both`.

## Development screens

[Timing summary](screens.csv) · [First AdamW](prodsB0.json) · [First Muon](prodsB1.json) · [Tile sweep AdamW](prodsC0.json) · [Tile sweep Muon](prodsC1.json)

These 524-update seed-741 comparisons paired products in an Inductor post-gradient pass before registration. The two letters in each label refer to down and gate/up. A dash keeps serial execution. The letters w and x use 64 × 128 dW tiles with weight first and caller first respectively. The letters p and k use 128 × 128 tiles with K128 and K256 respectively, weight first. A plus adds the [two-term reciprocal and directed scale](../inverse/README.md).

| Update / MXFP8 | Serial | Down only | Both 64 × 128 | Both with larger gate/up |
|---|---:|---:|---:|---:|
| AdamW first | 1.3210× | 1.3419× | 1.3407× | — |
| Muon first | 1.2312× | 1.2448× | 1.2450× | — |
| AdamW tile sweep | 1.3195× | 1.3456× | 1.3452× | 1.3628× |
| Muon tile sweep | 1.2295× | 1.2499× | 1.2490× | 1.2613× |

The tile sweep uses the plus variants for all parallel columns. Its serial column keeps the prior arithmetic. Compare ww+ and wp+ within each sweep to isolate the larger tile. With Muon, backward fell from 2.925 to 2.857 ms. The later registered runs removed the extra arithmetic change.

## Reproduce

Use the [HOME environment](../../../masked_e128/protocol.md) and new output directories. The two plan files should be identical. The reports read the archived controls under docs and the adjacent zero_guard folder.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
root=$(mktemp -d)
b="$root/overlap"
mkdir "$b"
ln -s "$PWD/docs/nvfp4_goal/masked_dense/refresh/zero_guard" "$root/zero_guard"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.confirm_dense_pack "$b" --overlap
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.confirm_dense_pack "$b" --muon-width 512 --overlap
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.probe_dense_adjoint 512 "$b/searchpar1.json" --tune
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES=$i
    opt=adamw
    order="x- w- xx ww"
    if [ "$i" = 1 ]; then opt=muon; order="ww xx w- x-"; fi
    python -P -m benchmarks.compare_dense_products "$opt" "$b/prodsB$i.json" --variants $order
    python -P -m benchmarks.compare_dense_products "$opt" "$b/prodsC$i.json" --reverse --variants w- w-+ ww+ wk+ wp+ k-+ p-+
done
CUDA_VISIBLE_DEVICES=1 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$b/overtrace1" python -P -m benchmarks.trace_dense_pack 512 "$b/overtrace1.json" --guards muon --overlap
python -P -m benchmarks.report_situ_products "$b" --sqlite "$b/overtrace1.sqlite"
python -P -m benchmarks.report_bidi_targets "$root/scorecard.csv"
python -P -m pytest -q tests/test_situ_down_parallel.py
```
