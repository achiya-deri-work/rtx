# E128 step overhead and a matched MXFP8 control

[Symmetric dense Muon](muon/README.md) improved NVFP4 training by 1.41% at 32K on E128. Giving both formats this solver yielded 1.318× for training and 1.29664× including validation every 100 steps and logging. All four training groups cleared 1.30× and all four wall groups missed. This supersedes the earlier Muon timings below. AdamW is unchanged.

[Local logging](cadence.csv) · [MXFP8 before and after fusion](mx.csv) · [Matched training and validation](timing.csv) · [Host and validation costs](overhead.csv)

The four-block E128 benchmark runs 64 sequences of 512 tokens per update. The model has width 768, 128 routed H128 experts, top four, a shared H512 expert and causal BF16 attention. The precision label covers QKV and O projections and the shared and routed SiTU experts in both directions. Measurements use Torch 2.15.0+cu132, fullgraph compilation, CUDA Graph replay, a GPU-resident byte stream and HOME RTX 5090s.

## Does logging hide the speedup?

Changing synchronous metric collection and local file flushing from every 25 updates to every update moved the paired speedup by at most 0.0023×. The small increases fall within the spread across groups. In this test the NVFP4 arm uses the [shared reductions](../README.md) and MXFP8 uses its original implementation. Keep this comparison separate from the faster MXFP8 control below.

| Optimizer | Flush interval | MXFP8 ms/update | NVFP4 ms/update | NVFP4 speedup |
|---|---:|---:|---:|---:|
| [AdamW](logtest0.json) | 25 | 36.557 | 26.691 | 1.3699× |
| AdamW | 1 | 36.559 | 26.702 | 1.3705× |
| [Muon](logtest1.json) | 25 | 38.965 | 29.364 | 1.3283× |
| Muon | 1 | 39.006 | 29.362 | 1.3305× |

Each precision ran 100 warmups and 800 timed updates per optimizer. Each 50-update block alternated the order of two windows. One read loss, accuracy and gradient norm back to the CPU every update and flushed a line to a local file. The other read 25 triplets together and printed the last one. Both formats saw the same windows. Cadence comparisons use adjacent batches, so small differences include batch and clock variation. Every history matched its archive. No validation ran inside this test. A file flush here drains the Python buffer without requesting durable storage.

The [earlier graph timing](../../../../../../transfer/README.md) separated forward and backward from clipping and the optimizer. For Muon at 32K the speedup changed from 1.390× for forward and backward to 1.3062× for the whole graph and 1.3061× through host readback. The NVFP4 graph took 29.921 ms including 6.46 ms of clipping and optimizer work. Its median gap between replays was 8.13 µs and p99 was 10.21 µs. These figures describe the graph before the shared reductions.

## Giving both precisions the same fusion

The MXFP8 plan previously combined all routed expert slots inside one opaque operation. The experimental plan exposes its saved BF16 expert outputs and the BF16 per-slot input gradients. The compiler can now combine the shared branch and residual with the weighted token reduction. In backward it can add the shared input gradient after rounding the routed sum to BF16. The four layers use the same ordering and vector settings as the NVFP4 experiment. MXFP8 still uses full-width slots, while NVFP4 reduces 128-column panels. The rewrite targets this specific compiled shape and rounding behavior. Public defaults are unchanged.

| MXFP8 only | Forward ms | Backward ms | Update ms | Paired gain |
|---|---:|---:|---:|---:|
| [AdamW](matched0.json) | 12.832 → 12.331 | 20.171 → 20.042 | 36.707 → 36.095 | 1.68% |
| [Muon](matched1.json) | 12.729 → 12.226 | 19.842 → 19.710 | 39.085 → 38.437 | 1.67% |

Each pair matched the archived seed 711 MXFP8 triplets over 524 updates and matched optimizer state, RNG and validation at updates 12, 140, 268, 396 and 524. Timed blocks contain 32 updates. The phase events sample the last replay in each block. The raw step files call the baseline `separate` and the new MXFP8 graph `publish`. Captured memory differences changed sign when the construction order changed across devices. These allocations do not establish memory savings.

## Matched full loops

| HOME 5090 | GPU training | Through readback | Including validation and logging | Wall groups ≥1.30× | MXFP8 → NVFP4 targets/s |
|---|---:|---:|---:|---:|---:|
| [0 AdamW](both0.json) | 1.35019× | 1.35014× | **1.32626×** | 4/4 | 857,797 → 1,146,867 |
| [1 Muon](both1.json) | 1.31534× | 1.31529× | **1.29428×** | 0/4 | 806,901 → 1,047,144 |

Both optimizers cleared 1.30× for training in every group. Scoring every 100 updates took 194–197 ms at the median, about 1.95 ms per update. Host time outside GPU training and validation averaged 14–29 µs per update. The AdamW MXFP8 validation at update 200 took 715 ms. That observation remains in the totals. The targets/s columns divide total training targets by summed wall time and can differ from the paired medians. Each trajectory reproduced all 1,700 archived training triplets and 17 primary validation scores. Replaying the same seed adds no independent learning evidence.

[Amortizing only the measured validation duration](estimates.csv) projects 1.304× with Muon every 200 steps and 1.308× every 300. Three and four groups respectively project above 1.30×. These are estimates. The study retained the original 100-update frequency.

Each arm took 100 warmup updates followed by 16 blocks of 100 updates. Each block evaluated the same 524,288 held-out targets in MXFP8 and flushed a local log line. The primary clock includes training, metric readback, validation and that flush. The separate gradient-disabled evaluation is a diagnostic outside this clock. It changes scores and is excluded from the primary comparison. Both runs use the original gradient-enabled scoring path. There are no network loggers, disk input or checkpoint writes in the timed interval. Compilation, capture, warmup, pauses and verification stay outside it.

All three experiments use the same four orders with four-second gaps. GPU 1 reverses the labels. Reported speedups use paired groups. The logging and full-loop estimates take the median of four ratios of median times. The same-precision fusion estimate inverts the median of candidate/control group ratios. The timing CSV includes the ratio of summed wall times and block p50, p95 and p99. With 16 blocks per arm the upper percentiles mainly describe the slowest observations.

## Reproduction

Use the [training environment and dataset](../../../../README.md), start at the repository root and use a fresh output directory. The device checks bind AdamW to HOME GPU 0 and Muon to HOME GPU 1. To audit the archived results alone, run the report command without a folder.

```sh
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES="$i"
  opt=adamw
  vec=(--vector 4 --lanes 32)
  if [ "$i" = 1 ]; then opt=muon; vec=(--vector 8 --lanes 16); fi
  python -m benchmarks.probe_situ_logging "$opt" "$out/logtest$i.json"
  python -m benchmarks.compare_situ_mx_output "$opt" "$out/matched$i.json" "${vec[@]}"
  python -m benchmarks.live_situ_mx_output "$opt" "$out/both$i.json"
done
python -m benchmarks.report_situ_mx_output "$out"
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_mx_output.py tests/test_moe_plan.py tests/test_situ_shared_output.py tests/test_moe_token_reduce.py
```
