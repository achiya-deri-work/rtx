# Where D512 forward time goes

The 4K output projection has a short GEMM and spends about two microseconds packing in either precision. Doubling tokens or expanding to QKV makes the GEMM speedup much larger. Both precisions read current BF16 X and W, materialize both row packs and return BF16 Y. Both retain the BF16 sources for backward.

## Independent measurements on the two HOME 5090s

The [GPU 0 trace](sx0.csv) and [GPU 1 trace](sx1.csv) give the median kernel duration in µs over 64 graph replays. Each pair of times is MXFP8 / NVFP4. The last column comes from separate unprofiled [GPU 0](sxtime0.json) and [GPU 1](sxtime1.json) compiled training runs with each forward and backward captured separately. Ratios use within-group medians.

| GPU | Projection | Pack | GEMM kernel | GEMM ratio | First start to last finish | Unprofiled forward | Forward ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | 4K O | 2.080 / 2.048 | 5.952 / 4.704 | 1.27× | 8.192 / 6.176 | 10.157 / 8.197 | 1.242× |
| 1 | 4K O | 1.984 / 1.984 | 5.712 / 4.544 | 1.26× | 8.000 / 5.952 | 9.977 / 7.928 | 1.281× |
| 0 | 8K O | 3.616 / 3.360 | 11.680 / 6.432 | 1.82× | 15.488 / 9.952 | 18.257 / 12.039 | 1.516× |
| 1 | 8K O | 3.488 / 3.232 | 11.072 / 6.416 | 1.73× | 14.848 / 9.920 | 17.968 / 12.053 | 1.492× |
| 0 | 4K QKV | 2.336 / 2.464 | 16.352 / 9.408 | 1.74× | 18.848 / 12.064 | 21.112 / 14.132 | 1.505× |
| 1 | 4K QKV | 2.272 / 2.368 | 15.584 / 9.024 | 1.73× | 18.144 / 11.680 | 20.276 / 13.948 | 1.448× |

The 4K O GEMM has 128 tiles of 128×128 for 170 SMs. Both formats launch 128 CTAs. Each CTA gets one output tile. NVFP4 has four K128 stages of work. Pipeline setup, scale operands and BF16 stores still matter. At 8K O the output grid contains 256 tiles. At 4K QKV it contains 384. MXFP8 launches that many CTAs, while the selected NVFP4 persistent grid uses 170. The comparison changes both work size and schedule. The traces establish duration and geometry, not the precise stall breakdown inside a GEMM.

On 4K O the NVFP4 GEMM kernel starts 0.576 µs before packing ends on both cards. Its measured duration includes setup and a dependency wait. The pack and GEMM times therefore overlap. MXFP8 has a positive gap of 0.192–0.288 µs instead. Within the graph, 4K O speeds up 1.33–1.34×. Median spacing between replays is 2.02–2.24 µs on this case. This spacing dilutes the isolated ratio. A full model need not pay the same boundary cost per layer. The [eight-call comparison](../../handoff/README.md) also missed 1.35×, so removing boundaries alone is insufficient.

The 4K O forward needs another 0.54–0.67 µs off its unprofiled medians to reach 1.35×. Prior work tried [short tiles and direct stores](../README.md), [TMA and asynchronous copies](../../cooperative/README.md), [unrolling and packing variants](../../handoff/turn/README.md). The next change worth measuring is reducing the number of times activation data crosses a kernel boundary, for example packing the O projection input while attention writes it. Include the producer, its backward requirements and any changed scale policy in the comparison.

These are fixed-schedule diagnostics. No joint winner was selected here. The 4K O backward ratio was 1.198× on GPU 0 and 1.238× on GPU 1 in this run. Use the [matched candidate study](../README.md) for the prior qualification and recheck the complete model before promotion.

## Reproduction

Use the [driver](../../../../../benchmarks/trace_projection_forward.py) and [extractor](../../../../../benchmarks/report_projection_forward.py) with Torch 2.15.0+cu132, CuTe DSL 4.9 and Nsight Systems 2025.6.3. The unprofiled test uses four groups of eight observations and four-second gaps, with 12 replays per observation. GPU 1 reverses capture order. The trace uses CUDA graph node tracing. The recorded schedule manifests are [here for GPU 0](sxtrace0.json) and [here for GPU 1](sxtrace1.json).

```bash
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  flags=()
  if (( i == 1 )); then flags=(--reverse); fi
  python -P -m benchmarks.trace_projection_forward "$out/sxtime$i.json" "${flags[@]}"
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$out/sxtrace$i" \
    python -P -m benchmarks.trace_projection_forward "$out/sxtrace$i.json" --trace "${flags[@]}"
  python -P -m benchmarks.report_projection_forward "$out/sxtrace$i.json" "$out/sxtrace$i.sqlite" > "$out/sx$i.csv"
done
```
