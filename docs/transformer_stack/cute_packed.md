# Packed MXFP8 tuning, cross-attention and head layouts

19 December 2026 · working tree based on `34ed0ae` · SM120 · CuTe DSL 4.7.0

[Raw paired timings and tuning trials](cute_packed.json.gz) · [Calibration guide](../attention_autotuning/plans.md) · [Layer and functional API](../flash_attention.md#projected-mxfp8-training)

## Projected cross-attention training

The original combined KV projection with Triton panels is the control.
The challenger uses the same weights, compact RoPE tables, RMSNorm,
learned per-head gain, BF16 projections and MXFP8 arithmetic. CuTe
handles packing, attention and reconstruction. Each timing includes
both inputs, all four projections, attention and their backward passes.
There is no optimizer or data loading. These are fixed schedules so
the comparison isolates the implementation from the cost of calibration.

| Pack, Q × KV per slot | Heads, width, mask | RTX 5090 | Triton ms | CuTe ms | Paired speedup | Peak MiB, A → B |
|---|---|---|---:|---:|---:|---:|
| 16 × 256 × 1024 | 8:8 D64 bidi | TUF | 0.540 | 0.538 | 1.002× | 67.1 → 73.6 |
| 4 × 256 × 4096 | 8:8 D64 bidi | Astral | 0.505 | 0.501 | 1.007× | 54.7 → 57.8 |
| 8 × 512 × 2048 | 8:8 D64 bidi | TUF | 0.646 | 0.624 | 1.035× | 67.1 → 73.6 |
| 2 × 512 × 8192 | 8:8 D64 bidi | Astral | 0.651 | 0.623 | 1.044× | 54.7 → 57.8 |
| 4 × 1024 × 4096 | 8:8 D128 bidi | TUF | 2.264 | 2.146 | 1.056× | 136.2 → 149.2 |
| 8 × 512 × 2048 | 8:2 D128 causal | Astral | 1.042 | 0.982 | 1.062× | 92.1 → 92.1 |
| 8 ragged slots, up to 512 × 4096 | 8:8 D64 bidi | TUF | 0.521 | 0.498 | 1.047× | 55.8 → 60.5 |

Treat both 256-query rows as ties at a 2% threshold. The other five
favored CuTe in all four timing groups. Extra allocated peak during graph
capture and replay increased by up to 13 MiB. The largest relative L2
difference across outputs and individual gradients was 0.127% against
the MXFP8 control. This measures implementation agreement. It does not
measure quantization error against BF16 or training convergence.

The ragged sample includes empty Q and KV slots. The original split
reconstruction implementation scored 0.958×. One grid now visits all
Q row tiles and then all K row tiles with independent extents, position
tables and partial reductions. That brought it to 0.973×. Changing the
forward tile from 128 to 64 queries reached 1.047× in a fresh repeat.
The tuner can compare both tiles on bidirectional D64 cross-attention.
This pack was used in development. Validate the winner on held-out packs
before applying the result to another distribution.

### Protocol

Torch 2.14.1+cu132, static fullgraph Inductor, four warmup steps,
CUDA graph replay and 16 observations per arm. The groups were
`ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB`, four seconds apart.
Both arms of each row ran on the same card. The latencies are medians.
The speedup uses within-group comparisons and can differ from dividing
the two displayed medians. The archive includes raw observations, group
ratios, p50/p95/p99, timing variation flags and one profiler breakdown
per arm. With only 16 observations, tail estimates are descriptive.
Source hashes identify the reviewed checkout. The earlier two-launch
measurements and setup screens preceded the final integration.

## Time to prepare an attention plan

The raw training tuner screens complete schedules against the layout's
default on every supplied profile. A quick search with cache reuse can
stop after two consecutive measured misses. It can try a nearby profile's
winner early and checks it again against the exact input distribution.
Refinement keeps the larger search. The projected tuner screens CuTe
and projection layout together before spending the remaining budget.

| Packed self-attention | Previous search | Quick search | Reused compiler objects | Exact winner reload |
|---|---:|---:|---:|---:|
| 16 images, bidi 8:8 D64 | 4.169 s | 2.671 s | 0.196 s | 1.33 ms |
| 12 mixed lengths, causal 8:8 D64 | 4.839 s | 4.012 s | 0.400 s | 1.52 ms |
| 32 × 512, causal 8:2 D128 | 4.574 s | 2.781 s | 0.168 s | 1.40 ms |

These are individual wall-clock samples. The archive labels the original
search `old`, the final quick search `objects` and the final warm run
`reuse`. It also retains intermediate `fast` and `warm` checks.
Each first search used a separate process and winner directory. The
third column of timings reuses compiled objects with a fresh winner
directory. The last column repeats the exact profile in that process.
The three original profiles selected the same schedules before and
after the change. The setup benchmark also rotates slot order separately.
Rotating the mixed pack changed its winner in both final processes.
The single training step checks finiteness and is unsuitable for
estimating throughput.

## Head coverage

Packed post-RoPE and normalized projected attention accept 4, 8, 12, 16,
24 and 32 query heads with any positive KV divisor, at D64 and D128.
The new projected layouts require output-state Q/K RMSNorm backward,
fixed or absent position tables, and BF16 attention output storage.
They also work with prepared memory, causal prefill and append-only
decode. The original 8:8 and 8:2 layouts retain their additional
precision and storage options. K gain stays off in public training.

The raw oracle expands shared K/V, runs independent eight-head Triton
chunks and sums gradients through indexing. Padding contributes zero
gradient. The projected checks include a dense FP32 reference, both
projection layouts and replay with changed offsets. For the compiled
12-head comparison the residual is a separate leaf so dX and the skip
gradient can each be checked. With the same input serving both roles,
Inductor fused the add into a BF16 `addmm`. The initial compiled combined
versus eager separate dX discrepancy was 0.57%. Holding combined QKV
fixed, compiled dX matched `torch.addmm` exactly and eager dX matched
`dy + (dQKV @ W)` exactly on both Torch versions. They differed by
0.522% relative L2. This difference is outside the attention kernel.
The tuner still rejects
any candidate that exceeds 0.5% relative L2 on the actual gradient set.

## Validation

Torch 2.14.1+cu132 and 2.15.0+cu132 each passed 245 tests on the two
RTX 5090s, one stack per card. Compute Sanitizer memcheck on 2.14.1
with CUDA 13.2 bindings reported zero errors in four targeted tests
covering 8:8, 12:3, 12:4 and 32:32 layouts. The wider head counts
received correctness checks. The paired performance table covers
eight query heads only.
The [follow-up](qualification.md) measures the wider geometries,
tests refinement on 8 GB laptops and compares full training steps.

## Reproduce

Run in the RTX environment from the checkout. Use one idle SM120 GPU.
Choose a fresh private directory for the compiler cache because the
files contain executable code.

```bash
export CUDA_VISIBLE_DEVICES=0 TORCHINDUCTOR_COMPILE_THREADS=1
work=$(mktemp -d)
export RTX_MXFP8_CUTE_CACHE_DIR="$work/objects"
for pack in images mixed short
do
    python -m benchmarks.bench_cute_setup "$work/first-$pack.json" "$pack"
    python -m benchmarks.bench_cute_setup "$work/reuse-$pack.json" "$pack"
done
for case in decoder long medium wide large causal ragged
do
    python -m benchmarks.bench_cute_cross "$case" "$work/$case.json"
done
python -m benchmarks.bench_cute_cross ragged "$work/small.json" --candidate combined_cute_small_query
```

```bash
python -m pytest -q \
    tests/test_cute_quick.py tests/test_cute_cross.py tests/test_projected_cute.py \
    tests/test_projected_attention_plans.py tests/test_attention_plans.py \
    tests/test_mxfp8_self_attention.py tests/test_mxfp8_cross_attention.py \
    tests/test_mxfp8_cute.py tests/test_mxfp8_flash_attention.py \
    tests/test_mxfp8_inference.py tests/test_mxfp8_gain.py
```
