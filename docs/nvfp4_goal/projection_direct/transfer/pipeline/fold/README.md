# Sharing D512 packing code between X and W

[Timing distributions](paired.csv) · [Search rankings](screens.csv) · [Generated code counts](resources.json) · [Registered schedule](../turns/README.md)

**Keep the registered packer.** The existing forward reached 1.306–1.337× dynamic MXFP8 with one call. Across eight independent calls it reached 1.382–1.391×. Sharing code cut static instructions by up to 60% at the same grid size, but each job still computes both candidate scales and both errors. No variant improved the held-out forward consistently across the two cards.

## D512 output projection at 4,096 tokens

These results come from held-out timing after separate searches on each GPU. The final column uses direct pairs with the registered schedule. Each comparison has its own timing samples.

| Search | GPU | Calls | Selected | F vs MX | B vs MX | F+B vs MX | F vs registered |
|---|---:|---:|---|---:|---:|---:|---:|
| [Shared](foldpair0.json) | 0 | 1 | 4_4608_3 | 1.312× | 1.393× | 1.369× | 0.999× |
| [Shared](foldpair1.json) | 1 | 1 | 8_4608_1 | 1.305× | 1.487× | 1.446× | 0.968× |
| [Preset](presetpair0.json) | 0 | 1 | 4_6144_1 | 1.264× | 1.402× | 1.372× | 0.989× |
| [Preset](presetpair1.json) | 1 | 1 | 12_6144_2 | 1.307× | 1.491× | 1.443× | 1.003× |
| Shared | 0 | 8 | Registered | 1.393× | 1.675× | 1.607× | 0.999× |
| Shared | 1 | 8 | Registered | 1.375× | 1.671× | 1.597× | 0.996× |
| Preset | 0 | 8 | 4_6144_2 | 1.392× | 1.675× | 1.606× | 1.003× |
| Preset | 1 | 8 | 4_7168_2 | 1.375× | 1.677× | 1.602× | 0.994× |

Only 1 of 16 selected single-call forward groups cleared 1.35×. All 16 eight-call forward groups cleared it and all 32 backward groups cleared 1.20×. The single-call registered medians were 7.54–7.65 µs versus 9.93–10.12 µs for MXFP8. The difference between registered p50 and MXFP8 p50 divided by 1.35 was 0.14–0.23 µs. This estimates the size of the remaining gap. The actual speedup gate uses paired groups.

## What changed

The registered packer has three copies of the encoding body. One handles W, one starts X and one finishes X on early warps. We tested sharing the body to reduce instruction footprint and checked the resulting code with cuobjdump. No work moved between forward and backward.

The configuration IDs are warps per block, grid warps and mode. Mode 0 is the registered control. Mode 1 selects the input, two outputs and scale once per job and uses a single grid-stride loop. Mode 2 shares the first job and keeps a separate X tail. Mode 3 keeps W separate and loops only over X. Each of the 9,216 warp jobs owns 256 BF16 elements. Lanes 16 apart split one K16 group, write four payload bytes each and share a scale byte written by the lower lane. The dependent GEMM waits for all writes.

The first search covered 27 alternatives. The second covered 19 variants of modes 1 and 2 with fixed multiplier selection. The only outer factors are 1/128 for X and 1/1024 for W. Dividing the rounded FP32 coefficients 1/6 and 1/4 by either factor is an exact exponent shift. Selecting the precomputed FP32 values preserves that rounding, including ties. The reciprocal refinement used to quantize the values remains intact.

### Compiler check on GPU 0

| Four warps per block, 7,168 warps | Static SASS instructions | Registers per thread | FP32 divisions in PTX |
|---|---:|---:|---:|
| Registered | 584 | 35 | 0 |
| Shared, mode 1 | 352 | 39 | 2 |
| Preset, mode 1 | 232 | 38 | 0 |
| Shared, mode 2 | 536 | 40 | 2 |
| Preset, mode 2 | 424 | 32 | 0 |

All inspected kernels had zero stack bytes and no local loads or stores. Static counts include both sides of branches and count loops once. Removing the divisions worked as intended. The timing results do not support adding the extra choices to runtime tuning.

## Protocol

Both HOME RTX 5090s ran PyTorch 2.15.0+cu132 and CuTe DSL 4.9.0 on SM120a. Each forward reads fresh BF16 activations [4096,512] and weights [512,512] and includes packing and GEMM. Every NVFP4 schedule retains BF16 sources for backward, uses the same K128 GEMM, computes 64×64 dW first and uses cooperative dX. MXFP8 uses dynamic training plan 1. No optimizer or adjacent modules are in these graphs.

We chose the lowest median forward latency with backward traffic separately at each graph depth. Search checks compare every NVFP4 schedule against the registered path on two input seeds, including output, dX, dW and CUDA RNG state. Held-out graphs repeat checks on four more seeds. One call and eight distinct calls are independent workloads. GPU 1 reverses capture and timing order. Four groups follow ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second pauses. Each arm has 16 samples of 12 replays. Speedup is the reciprocal median of the four within-group candidate/control latency ratios. The CSV includes p50, p95 and p99 per call. Only MXFP8 comparisons use the 1.35× forward and 1.20× backward gates.

## Reproduce

Run from the repository root on idle cards with the RTX development environment active. Use a new output directory. The inspector keeps the compiler artifacts in a separate directory.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES=$i
    flags=()
    if [ "$i" = 1 ]; then flags=(--reverse); fi
    for study in fold preset; do
        mod="benchmarks.probe_projection_$study"
        screen="$out/$study$i.json"
        python -P -m "$mod" "$screen" "${flags[@]}"
        python -P -m "$mod" "$out/${study}pair$i.json" --screen "$screen" "${flags[@]}"
    done
done
python -P -m benchmarks.report_projection_fold "$out"
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.inspect_projection_fold "$out/code"
python -P -m pytest -q tests/test_projection_{fold,bf16,split_fit,pipeline}.py
```
