# E32 expert input transpose in backward

**Keep the registered [parallel dY schedule](../dy/README.md) with the original 32-row derivative and joint input pack.** Moving the transpose earlier changed backward by +0.02% on GPU 0 and +1.11% on GPU 1. Only five of eight interleaved groups improved. No tested change reached 1.35× against full MXFP8 in either direction. No public defaults changed.

The [paired measurements](phases.csv) include input and weight preparation, both projections, SiTU, FP32 combine, FP32 incoming gradient, both weight gradients, input gradients and route gradients. The assignments are balanced and shuffled, with 8,192 tokens, D512, 32 H128 experts, top four and 1,024 slots per expert. The router, shared branch and optimizer are outside the comparison. Both NVFP4 arms apply `dy_tile="64x64x128_parallel"` to the archived `nv` plan at capture time. The same RNG rewrite runs in both. The earlier [comparison protocol](../README.md) applies, including 24 forward and backward replays per observation, four groups, four-second gaps and reversed labels on GPU 1.

| RTX 5090 | Backward vs current | Joint vs current | F vs MXFP8 | B vs MXFP8 | Joint vs MXFP8 |
|---|---:|---:|---:|---:|---:|
| [GPU 0](early0-0.json) | 1.0002× | 1.0013× | 1.248× | 1.279× | 1.267× |
| [GPU 1](early0-1.json) | 1.0111× | 1.0108× | 1.252× | 1.307× | 1.289× |

## What overlapped

The input transpose needs only the saved NVFP4 rows, their scales and the original signs. The stochastic gradient scale packs need the two maxima produced after the SiTU derivative. The [prototype](../../../../benchmarks/situ_early_x.py) submits the hidden projection and derivative on the caller stream, with a separate stream for the input transpose. It rejoins before reduction and rounding. It preserves expert-local RHT16, both 4/6 candidates, the exact FP32 correction and Philox offsets.

On GPU 1 the [12-replay trace](trace1.json) shows a median 22.38 µs transpose, with [4.54 µs of overlap](overlap.csv) with the hidden projection and 4.51 µs with the derivative. Later rounding cost 3.74 µs. The original joined pack including rounding took 18.42 µs. Full backward spans were 136.10 µs originally and 134.40 µs with the split. Inductor also reordered the final dX and dW work. These numbers describe the compiled schedules and cannot isolate a pure stream effect. [Resident allocation](prof1.json) stayed at 37,880,832 bytes for each graph pair with no growth over 32 warm replays.

## Screens

[All timings](screens.csv) are forward plus backward in µs. Each candidate has 14 randomized samples of 24 replays after four warmup rounds. These are selection measurements. Every variant matched the reference output, four gradients and final CUDA generator bytes on replay with changed inputs, zero rows, changed weights and new assignments.

* The full transpose screen on [GPU 0](screen0.json) and [GPU 1](screen1.json) crossed three tile layouts and five submission orders. Both favored `hidden_64_256` in the screen, leading to the paired measurements above.
* The prefix screen on [GPU 0](prefix0.json) and [GPU 1](prefix1.json) moved 2–28 whole experts early and packed the rest in the scale launch. The best of 24 schedules improved the median by less than 0.1% on either board.
* The [derivative screen](../../../../benchmarks/probe_situ_derivative_math.py) on [GPU 0](math0.json) and [GPU 1](math1.json) tried 19 configurations. The five fields give rows, dW unrolling, packed FP32 butterfly arithmetic, BF16 decode of FP4 pairs and the partner variation (0 original, 1 BF16 decode, 2 packed arithmetic, 3 both). Decoding FP4 through BF16 is exact. Both methods expand to FP32 before arithmetic. The 16-row variants all slowed the layer. None of the other changes improved either median.

## Reproduce

Use the [parent environment](../README.md) and a fresh output directory.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for card in 0 1; do
    export CUDA_VISIBLE_DEVICES=$card
    reverse=()
    if ((card)); then reverse=(--reverse); fi
    python -m benchmarks.probe_situ_early_x "$out/screen$card.json"
    python -m benchmarks.probe_situ_early_x --prefix "$out/prefix$card.json"
    python -m benchmarks.probe_situ_derivative_math "$out/math$card.json"
    python -m benchmarks.compare_situ_compact_banks "$out" 0 --variant early "${reverse[@]}"
done
CUDA_VISIBLE_DEVICES=1 nsys profile -c cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -t cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o "$out/prof1" python -m benchmarks.profile_situ_compact_banks "$out/prof1.json" 0 --x-study
python -m benchmarks.report_situ_mx "$out/prof1.sqlite" "$out/trace1.json"
python -m benchmarks.report_situ_early_x "$out"
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_overlap.py tests/test_situ_hidden_panels.py tests/test_situ_scatter_dy.py tests/test_situ_parallel_dy.py
```
