# D512 O at 4K · work distribution and graph submission

**Keep the [registered 7,168-warp producer](../turns/README.md) and K128 GEMM.** All 50 new combinations passed the compiled correctness screen on each HOME RTX 5090. The three searches on each board selected a new single-call candidate. None of those six choices cleared the 1.35× forward goal in any held-out group against dynamic MXFP8. All 24 backward groups cleared 1.20×. The eight-call searches all selected the incumbent.

[Screen results](screens.csv) · [Paired p50, p95, p99 and speedups](paired.csv) · [Submission diagnostics](queue.csv)

## Independent training comparisons

Fresh BF16 X of shape 4096 × 512 and W of shape 512 × 512 are packed on every forward. The NVFP4 path fits both 4/6 scales, retains BF16 references, and uses cooperative dX with 64×64 dW first. MXFP8 uses the previously selected dynamic training plan 1. Ratios above one favor the candidate. The last column uses a separate direct comparison. Do not divide ratios across pairings to infer a third time.

| Schedule | GPU | Forward µs | F vs MX | B vs MX | F+B vs MX | F vs incumbent |
|---|---:|---:|---:|---:|---:|---:|
| 64×128 | 0 | 7.999 | 1.253× | 1.404× | 1.367× | 0.948× |
| 64×128 | 1 | 7.669 | 1.295× | 1.482× | 1.438× | 0.978× |
| Concurrent fits | 0 | 8.308 | 1.238× | 1.411× | 1.370× | 0.982× |
| Concurrent fits | 1 | 7.676 | 1.286× | 1.496× | 1.442× | 0.969× |
| K256 | 0 | 7.860 | 1.257× | 1.407× | 1.373× | 1.021× |
| K256 | 1 | 7.564 | 1.318× | 1.491× | 1.449× | 1.005× |

The independently paired incumbent reached 1.290–1.322× forward at one call. Across eight independent inputs and weights per graph it sustained 1.377–1.395× forward and 1.601–1.607× F+B across both sets of MXFP8 pairings. Those longer graphs amortize the cost of replay. They remain a separate workload.

## What changed

- [Half tiles](../../../../../../benchmarks/probe_projection_half_tile.py) double the block count from 128 to 256 and halve the math warps per block. This can expose work to the other 42 SMs but doubles the number of W tile requests. Twelve schedules varied loader warps, stripe and stages. The fastest new eight-call schedule took about 9% longer than the incumbent on each card.
- [Concurrent fits](../../../../../../benchmarks/probe_projection_split_fit.py) assign a different lane to each scale choice. Lanes eight apart either read the same data or broadcast it with shuffles. Lanes sixteen apart add the two half-block errors in FP32. The store owner keeps /6 on ties. Twenty-two combinations varied the warp count, jobs per warp and broadcast. The two-stream test compared payload and scale bytes against the original encoder including signed finite BF16 patterns and neighbors of rounding boundaries.
- [K256](../../../../../../benchmarks/probe_projection_double_k.py) uses two input rounds instead of four. The two 36 KiB shared stages leave room for two or four exchange slots per warp. Sixteen combinations coupled the exchange size with prefetch, stripe and loader count. The direct forward comparison won three groups on GPU 0 and two on GPU 1. The best new schedules at eight calls took 5.5–6.2% longer. The one-call result is too variable to expand the runtime portfolio.

These are experiments in the benchmark harness. The half-tile probe reuses the dense dW layout and installs its own warp store. Runtime legality checks and persistent tuning keys are unchanged. For this shape a short portfolio remains preferable. A new option would need repeatable gains in an independent comparison at the requested graph depth. The fastest single-call screen entry alone was a poor predictor in all three families.

## Testing host submission

The [queue experiment](../../../../../../benchmarks/probe_projection_queue.py) used the registered schedule throughout. Each cell shows GPU 0 / GPU 1 speedup over MXFP8. Each connection setting ran in a separate process. GPU 1 ran the settings in the reverse order.

| Mode | Default connections | One connection |
|---|---:|---:|
| Split F, fresh events | 1.328 / 1.319 | 1.348 / 1.334 |
| Split F, reused events | 1.317 / 1.315 | 1.344 / 1.330 |
| Split F, pre-queued | 1.265 / 1.246 | 1.268 / 1.284 |
| Joint F+B, outer markers | 1.588 / 1.528 | 1.588 / 1.531 |

Reusing CUDA events reduced median host submission for twelve NVFP4 training replays from about 213 to 201 µs with default connections. Forward GPU time barely moved. A diagnostic delay on the same stream before the first event let the host queue all twelve replays first. The first event was still pending after submission for every queued sample. Pre-queuing failed to close the gap. These measurements give little support for host starvation as the main cause. They do not isolate driver or device scheduling costs. The connection setting alone did not clear 1.35× on either board. Leave it unchanged.

## Method and reproduction

Torch 2.15.0+cu132, CuTe DSL 4.9.0, SM120. The screens used fullgraph compilation and randomized graph timing with four warmups and 16 retained samples. They checked bitwise outputs, gradients and CUDA RNG advancement on two changed inputs. Selection minimized median forward time with backward between calls. Four more draws checked each held-out comparison before and after timing. The queue probe separately verified joint and split outputs, gradients and RNG state, and saw zero live allocation growth.

Each direct pair used ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps. GPU 1 reversed assignments. Each sample averaged 12 replays, with 16 samples per arm. Ratios use the reciprocal median of the four within-group candidate/control time ratios. Tails describe sample averages. The measurements exclude the optimizer and surrounding encoder.

Run in the [HOME environment](../panels/README.md#reproduce) on idle boards. The [source patch](measured.patch) reproduces the measured scripts before import spacing, a lint annotation and a result dictionary formatting change. Use a disposable checkout for exact hash reproduction. The offline report reads the original records directly.

```bash
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    opts=()
    settings=(0 1)
    if [ "$i" = 1 ]; then opts=(--reverse); settings=(1 0); fi
    for mode in half:half_tile split:split_fit wide:double_k; do
        tag=${mode%:*}
        module=benchmarks.probe_projection_${mode#*:}
        python -P -m "$module" "$out/$tag$i.json" "${opts[@]}"
        python -P -m "$module" "$out/${tag}pair$i.json" --screen "$out/$tag$i.json" "${opts[@]}"
    done
    for single in "${settings[@]}"; do
        (
            unset CUDA_DEVICE_MAX_CONNECTIONS
            if [ "$single" = 1 ]; then export CUDA_DEVICE_MAX_CONNECTIONS=1; fi
            python -P -m benchmarks.probe_projection_queue "$out/queue$single$i.json" "${opts[@]}"
        )
    done
done
python -P -m benchmarks.report_projection_split_fit "$out"
python -P -m pytest -q tests/test_projection_{bf16,split_fit,panels,pipeline}.py
```
