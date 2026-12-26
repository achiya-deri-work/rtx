# H128 weight layout at 8,192 tokens

**Keep the current two-layout training kernel.** Rebuilding both packed weight transposes in backward cleared 1.35× full MXFP8 in forward and backward in all eight immediate-reuse groups. With memory traffic between updates, forward cleared the threshold in three of eight groups. Full update speed versus current NVFP4 changed by less than 0.6% in either direction, and the two cards disagreed consistently.

[Paired groups, p50, p95 and p99](timing.csv) · [Selection screens](screens.csv) · [Layout and synchronization](layout.md) · [Raw runs](runs/) · [Driver](../../../benchmarks/compare_situ_dual_fit.py)

## Paired trials

The workload is one routed SiTU layer, E128, top four, D768, H128, capacity 256. Both controls include packing, two forward projections, activation, FP32 weighted combination, all gradients and five-step CuTe Muon. The input assignments are already balanced. Routing, the shared branch, the rest of the decoder, host metrics and validation are outside this timer. The NVFP4 paths receive fresh BF16 absmax summaries after each update and use inline stochastic rounding. The MXFP8 baseline uses MXFP8 for all six GEMMs. These results are separate from the [dynamic scorecard](../coverage.csv).

Throughput ratios above one favor the new schedule. F+B uses the sum of forward and backward within each sample. Update includes clipping and the optimizer.

| Deferred banks | GPU | Sweep | F / MX | B / MX | F+B / MX | Update / MX | F+B / NV | Update / NV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Down](runs/tdd0.json) | 0 | None | 1.314 | 2.084 | 1.767 | 1.185 | 1.0144 | 1.0021 |
| [Down](runs/tdd1.json) | 1 | None | 1.339 | 2.081 | 1.785 | 1.187 | 1.0024 | 0.9950 |
| [Both](runs/split0.json) | 0 | None | 1.375 | 1.985 | 1.751 | 1.186 | 1.0068 | 1.0012 |
| [Both](runs/split1.json) | 1 | None | 1.397 | 1.985 | 1.760 | 1.185 | 0.9971 | 0.9949 |
| [Both](runs/sweep0.json) | 0 | 256 MiB | 1.337 | 1.991 | 1.728 | 1.186 | 1.0123 | 1.0028 |
| [Both](runs/sweep1.json) | 1 | 256 MiB | 1.352 | 1.999 | 1.739 | 1.185 | 1.0006 | 0.9961 |

With immediate reuse, GPU 0 saved 10.05 µs in forward and spent another 7.35 µs in backward at the median. GPU 1 saved 10.99 µs in forward, spent another 10.72 µs in backward and added 6.04 µs in Muon. Each GPU 0 group favored delaying both on complete updates. Each GPU 1 group favored ordinary packing. The sweep reproduced the direction on each board. The sweep reads and writes a 256 MiB buffer before every forward outside event timing. It probes sensitivity to intervening work. There is no measured cache hit rate or full decoder result here.

## What changed

* Sharing scale division across lanes and using packed FP32 multiply and subtract had inconsistent effects. The adjacent-lane version initially changed output bytes when the compiler contracted arithmetic. Restoring the explicit BF16 decode kept the same arithmetic as the original weight loader. The [first screens](runs/step0.json) use `normal-inline` for the matched NVFP4 timing control. [GPU 1](runs/step1.json) used AdamW in that screen only.
* Sharing reciprocal refinement across eight token channels matched all [200,605,440 FP32 quotients](equalcheck.json) for 65,280 finite BF16 values including signed zeros and all 3,073 legal clamped BF16 peak square roots. The [combined grid](reuse0.json) went from 74.28 to 74.87 µs on GPU 0 at E128. The ordinary division remains in use.
* The [retention screen](runs/retain0.json) paired different cache priorities with explicit release of the down payload. No policy delivered the required forward improvement on [both cards](runs/retain1.json).
* The new 128-thread transpose reads 16 bytes per thread, exchanges nibbles within the warp and requires one CTA barrier. Across both banks, median backward dropped from 230.89 to 223.85 µs on [GPU 0](runs/shiftv0.json) and from 226.53 to 220.60 µs on [GPU 1](runs/shiftv1.json) against the previous deferred implementation.
* The down-only schedule issues its transpose alongside the down weight gradient. The split schedule adds a second pair for the gate/up transpose and the hidden gradient. The [combined launch](runs/overbank0.json), [split launch](runs/hidden0.json) and [two independent chains](runs/waves0.json) all passed the changing-input checks. The final split schedule starts the down transpose first in the first pair and the hidden gradient first in the second. The incremental capture peak was unchanged at 588.13 MiB. Both schedules save one orientation across the forward/backward boundary.

## Reproduction

Use the [parent environment](../published_grid/priority/solver/partners/README.md) on two idle HOME RTX 5090s. Run from the repository root. The driver checks each arm against FP32 and checks NVFP4 equivalence on three changing updates, including gradients, optimizer state, new weight summaries and CUDA RNG. The NVFP4 pair also checks final tensor equality. The tests compare every reconstructed payload and scale byte on changed weights, inputs and assignments. No additional convergence runs are inferred.

Each pair has 24 warmups per arm then four groups in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four seconds between groups. A is the control. Each sample averages six complete updates. GPU 1 reverses construction and comparison order. Ratios use the reciprocal median of within-group median candidate/control time ratios. Short screens use alternating order and are only for selection.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
mkdir "$out/runs"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.check_situ_division "$out/equalcheck.json"
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.probe_situ_dual_fit "$out/reuse0.json" reuse joint reuse_scalar paired --shapes 0 1 2 3
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  rev=""
  if [ "$i" = 1 ]; then rev=--reverse; fi
  python -m benchmarks.compare_situ_dual_fit "$out/runs/tdd$i.json" cute tdD-inline --pair tdD-inline $rev
  python -m benchmarks.compare_situ_dual_fit "$out/runs/split$i.json" cute revBoth-inline --pair revBoth-inline $rev
  python -m benchmarks.compare_situ_dual_fit "$out/runs/sweep$i.json" cute revBoth-inline --pair revBoth-inline --pressure $rev
done
python -m benchmarks.report_situ_dual_fit "$out"
python -m pytest -q tests/test_situ_delay_bank.py tests/test_situ_bank_priority.py tests/test_situ_published_grid.py tests/test_frozen_situ.py
```

The down-only pair preceded removal of an unused temporary allocation at capture. The replay kernels were unchanged. The split and sweep measurements use the cleaned-up capture. Run `python -m benchmarks.report_situ_dual_fit` without a directory to audit the archived runs.
