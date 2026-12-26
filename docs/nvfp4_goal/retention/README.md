# Streaming the final BF16 weight read

On the 128-expert H128 layer, giving consumed BF16 weights lower L2 priority improved forward by **4.25–4.44%** on the two HOME 5090s. Forward plus backward improved **2.00–2.13%**. The compiled layer still misses 1.35× forward against full MXFP8. The smaller E64 result was mixed on total time.

## Confirmed layer measurements

Both variants use [block maxima](../bank_scales/README.md), the same current BF16 operands, square 16 × 16 rounding, 4/6 selection, RHT16, MS-EDEN backward and FP32 combine. The change only affects the last load of each BF16 weight inside the [square packer](../../../rtx/kernels/situ_square_weights.py). Each call produces both packed orientations. The original BF16 values have no remaining consumer in that layer, while the packed weights, token activations and backward layouts still need cache space.

| E / tokens / k / D | GPU | F vs ordinary NV | B vs ordinary NV | F+B vs ordinary NV | F vs MX | B vs MX | F+B vs MX |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 / 8192 / 4 / 768 | 0 | 1.0444 | 1.0044 | 1.0213 | 1.1158 | 1.9237 | 1.5773 |
| 128 / 8192 / 4 / 768 | 1 | 1.0425 | 1.0033 | 1.0200 | 1.1292 | 1.9757 | 1.6138 |
| 64 / 4096 / 8 / 1024 | 0 | 1.0027 | 0.9950 | 0.9989 | 1.2159 | 1.8228 | 1.5900 |
| 64 / 4096 / 8 / 1024 | 1 | 1.0055 | 1.0003 | 1.0021 | 1.2469 | 1.8767 | 1.6356 |

[Registered GPU 0](evreg0.json) · [Registered GPU 1](evreg1.json) · [Group ranges and p50/p95/p99](../scorecard.csv) · [Full coverage](../coverage.csv)

The paired NVFP4 comparison measured E128 forward at 174.42 → 167.02 µs and 170.97 → 163.82 µs. All eight forward groups favored streaming, by 3.87–4.56%. Each arm uses 16 samples of 12 full training replays. Each pair uses ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Ratios are reciprocal medians of the four candidate/control group ratios. Raw `incumbent` groups label ordinary NVFP4 as `mx`. The top-level groups use genuine full MXFP8. Comparison and graph capture order reverse on the second GPU. Both phases use one schedule. The router, shared expert and optimizer are outside these timings.

## Hardware counters

Two Nsight Compute application captures of E128, with streaming second on GPU 0 and first on GPU 1. Each forward follows eight full replays of the corresponding layer. The table sums ten kernel counters per forward in decimal MB. Profiling used no clock change or profiler cache flush. These counters are diagnostic. All timing comparisons above are independent and unprofiled.

| GPU | DRAM read MB | DRAM write MB | DRAM total MB | L2 MB |
|---|---:|---:|---:|---:|
| [0](traffic0.csv) | 123.18 → 104.64 | 102.74 → 107.73 | 225.92 → 212.37 | 514.74 → 513.85 |
| [1](traffic1.csv) | 123.22 → 105.37 | 106.47 → 105.64 | 229.69 → 211.01 | 515.12 → 514.00 |

The initial 25.2 MB down scan still comes from DRAM. Fewer reads occur during the mixed grid, subsequent gate pack, input scatter and first down panel. L2 traffic changes by less than 0.3%. The effect is consistent with allocating more cache to data with future consumers. Writeback traffic varies. A single profiled forward per variant on each GPU limits precision.

## Search and validation

The [isolated GPU 0](reten0.json) and [GPU 1](reten1.json) screens covered all five H128 misses. Keeping scanned weights at high priority was attractive on warm E128 inputs, about 72 µs versus 74 µs for ordinary packing. After a 256 MiB cache sweep that same choice cost 113–117 µs versus 106–110 µs. Early eviction at the second read instead improved the cache-pressured case and lost on warm inputs. The [GPU 0](rlay0.json) and [GPU 1](rlay1.json) full-layer screens picked the latter on E128 and E64. Only this option entered the runtime.

The new `down_stream` and `gate_stream` schedules extend the two dynamic CTA reductions. They use PTX `createpolicy.fractional.L2::evict_first` with a 128-bit load. Cache placement is a hardware hint. The [experimental tuner](../../../rtx/autotune/situ_experts.py) tries the streaming and ordinary CTA variants early when the two BF16 banks occupy at least 64 MiB in total. This is a search priority, not an automatic selection. Dynamic square weights use revision 22. Existing fixed scales and public defaults are unchanged.

[Three cold eight-trial searches on GPU 0](evtune.json) chose `down_stream` at E128, `gate` at E64 and `gate_cta` at E36. Only the E128 eight-trial search included streaming. E128 measured 422.7 µs combined against 430.7 µs for the otherwise identical CTA schedule. Every trial passed. Repeated calls loaded the same plans from the new cache and preserved CUDA RNG state.

The isolated screens compare all ten preparation outputs byte for byte on zero, tiny, standard and small normal draws. The registered comparisons check against a high-precision reference and require identical NVFP4 outputs, all four gradients and final RNG state over three changing draws. The [operator tests](../../../tests/test_situ_overlap.py) also exercise offset inputs, eager and compiled equalization, changing graph inputs, partial gradients and both bank orders. No change to numerical policy or new convergence result is claimed.

## Reproduction

Run at the repository root on idle 5090s with Torch 2.15.0+cu132 and CuTe DSL 4.9. These timings use fullgraph compilation and CUDA Graph replay.

```bash
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.probe_situ_retention "$out/reten0.json" 3 1 6 0 5
python -m benchmarks.probe_situ_retention "$out/rlay0.json" 3 6 --layer
python -m benchmarks.probe_situ_static_finish "$out/evreg0.json" 3 6 --selection stream
python -m benchmarks.probe_situ_partner_tile "$out/evtune.json" 3 6 1 --first-hit
export CUDA_VISIBLE_DEVICES=1
python -m benchmarks.probe_situ_retention "$out/reten1.json" 5 0 6 1 3
python -m benchmarks.probe_situ_retention "$out/rlay1.json" 6 3 --layer --reverse
python -m benchmarks.probe_situ_static_finish "$out/evreg1.json" 6 3 --selection stream --reverse
python -m pytest -q tests/test_situ_overlap.py tests/test_situ_square.py tests/test_mxfp8_situ.py tests/test_situ_publish.py tests/test_nvfp4_goal.py tests/test_eden_banks.py
for gpu in 0 1; do
  flags=()
  if [ "$gpu" = 1 ]; then flags+=(--reverse); fi
  CUDA_VISIBLE_DEVICES=$gpu ncu --profile-from-start off --cache-control none --clock-control none --replay-mode application --graph-profiling node --metrics gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active -o "$out/ncu$gpu" python -m benchmarks.probe_situ_retention "$out/unused.json" 3 --counters "${flags[@]}"
  ncu --import "$out/ncu$gpu.ncu-rep" --page raw --csv --print-units base > "$out/raw$gpu.csv"
  python -m benchmarks.report_situ_retention "$out/raw$gpu.csv" "$out/traffic$gpu.csv"
done
```
