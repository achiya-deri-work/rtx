# D512 compiled kernel reuse

[Full timings](timings.csv) · [Startup profiles](profiles.csv) · [AdamW records](adamw.json) · [Muon plus AdamW records](muon.json) · [Parent comparison](../README.md)

**Compiled kernel reuse makes NVFP4 faster over 1,500 D512 updates.** Both precisions get the same cache policy. The 1.25× goal holds in the training loop. It remains out of reach at this run length when setup is included.

| Optimizer | MXFP8 setup, off → reuse | NVFP4 setup, off → reuse | MXFP8 total with reuse | NVFP4 total with reuse | Speedup with setup, off → reuse | Loop with reuse |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 8.47 → 3.60 s | 13.53 → 4.13 s | 13.26 s | 11.23 s | 0.879× → **1.181×** | 1.359× |
| Muon + AdamW | 8.30 → 3.61 s | 13.56 → 4.11 s | 15.78 s | 13.77 s | 0.879× → **1.146×** | 1.259× |

Each cell uses two fresh processes per format and policy. Speedup divides median MXFP8 time by median NVFP4 time. AdamW used GPU 0 and Muon plus AdamW used GPU 1, both RTX 5090s. The four uninstrumented pairs on each GPU used disabled, reuse, reuse, disabled in that order. Precision order reversed each pair and across boards. The individual ratios with reuse were 1.180–1.181× and 1.146–1.147×.

Each process used the [same clocks](../README.md#what-the-clocks-include), 8,192 tokens per update and saved choices. Setup includes model construction through update 12. Sixteen consecutive 93-update windows follow. No process searched again. All 16 matched the parent loss, accuracy and gradient norm at every step and the 16-batch validation for their own precision. This checks replay correctness. The [three-seed quality comparison](../../README.md) still shows a fixed-data loss penalty.

## Where the difference comes from

Each profile begins with the RTX schedules and both Inductor FX graphs cached. CuTe still builds 26–28 kernels for NVFP4 and 31–32 for MXFP8 without object reuse. The extra NVFP4 expense comes from individual builds. CuTe compiler passes alone took 5.95–6.03 s against 2.75–2.84 s. Generating IR took 2.06–2.09 s against 0.97–1.02 s.

| Optimizer | Precision | CuTe compile and JIT, disabled → reuse | Objects loaded | Load calls | Torch after reuse |
|---|---|---:|---:|---:|---:|
| AdamW | MXFP8 | 5.47 → 0.32 s | 28 | 21 ms | 2.61 s |
| AdamW | NVFP4 | 10.14 → 0.31 s | 23 | 18 ms | 3.02 s |
| Muon + AdamW | MXFP8 | 5.33 → 0.31 s | 29 | 22 ms | 2.66 s |
| Muon + AdamW | NVFP4 | 10.07 → 0.31 s | 25 | 20 ms | 3.00 s |

The startup profiles use exclusive wall time under Python monitoring through update 12. Torch includes Dynamo, Inductor and FX graph lookup. Object load measures the explicit TVM module loads. Lazy driver work may also occur elsewhere. The JSON per-factory intervals are inclusive and overlap these columns. Three benchmark-local kernels still compile in every arm, covering rotary forward and backward and ordered embedding. They live outside the RTX source fingerprint.

Filling a fresh private directory took 9.71 s through setup for MXFP8 and 14.99–15.12 s for NVFP4. The Muon NVFP4 fill already found two shared optimizer objects from MXFP8. The remaining objects were new. Each board used about 3.1 MiB for both formats. A one-off job pays the export cost. Enable reuse for repeated jobs on the same GPU and software stack.

## Reproduction

Follow the [D512 commissioning and local FX cache steps](../README.md#repeating-the-local-compiler-cache-check) first. Keep the same environment, device visibility, schedules, compiler directories and seed 742 reference. Use a trusted local filesystem. Objects execute native code. Use a unique directory per board with no other writers.

```bash
set -eu
folder="$work/512-$i"
out="$work/objects"
mkdir -p "$out"
mkdir -m 700 "$out/cache$i"
unset RTX_EXPERT_CUTE_CACHE_DIR
first="nv mx"
second="mx nv"
if [ "$i" = 1 ]; then first="mx nv"; second="nv mx"; fi
for phase in reference cold hot refRun warmRun nextRun ref2Run; do
    case "$phase" in
        ref*) unset RTX_CUTE_OBJECT_CACHE_DIR ;;
        *) export RTX_CUTE_OBJECT_CACHE_DIR="$out/cache$i" ;;
    esac
    case "$phase" in
        cold|refRun|nextRun) order=$first ;;
        *) order=$second ;;
    esac
    flags=()
    if [[ "$phase" == *Run ]]; then flags=(--full); fi
    for k in $order; do
        TORCHINDUCTOR_CACHE_DIR="$folder/compiler-$k" \
            python -P -m benchmarks.trace_dense_compiler "$i" "$folder" "$k" \
                "$out/$phase$i$k.json" "${flags[@]}"
    done
done
```

Once both boards finish, use `python -P -m benchmarks.report_dense_objects --inputs "$work/objects" --folder "$work/report"` against the parent deployment report. Rebuild the archived tables offline with `python -P -m benchmarks.report_dense_objects` and run `python -P -m pytest -q tests/test_dense_objects.py`.
