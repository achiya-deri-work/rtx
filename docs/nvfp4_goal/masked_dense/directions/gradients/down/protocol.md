# Down weight gradient protocol

Use the same [matched D512 source study](../source/protocol.md) with 8,192 positions per update. The attention core is BF16 with QK RMSNorm, RMS prenorm, FP32 RoPE tables and bidirectional visibility. QKV, O and SiTU continue to use NVFP4 in both passes. Optimizer settings and schedules are frozen. This experiment changes the operand paired with the incoming gradient in the down weight product.

| Key | SiTU activation source | Outer scale after rotation | Other SiTU backward operands |
|---|---|---:|---|
| nn | Packed forward output | 2 | Packed |
| scale | Packed forward output | 0.25 | Packed |
| z | Saved BF16 gate/up pairs | 2 | Packed |
| both | Saved BF16 gate/up pairs | 0.25 | Packed |
| full | Saved BF16 gate/up pairs | 0.25 | Original BF16 X and weights |

## Why reduce the outer scale?

The activation is bounded by 100. A normalized order-16 Hadamard transform has absolute row sum 4, bounding each rotated value by 400. The block scale for mapping the peak to 4 therefore needs to represent at most 100. E4M3 times 0.25 reaches 112. Even the packed path stays within this bound with allowance for forward rounding. For a forward group of peak at most 100 the two scale candidates are at most 25 after rounding. For peak/6 the largest decoded value is at most 108. For peak/4 the next code above 4 is 6 and its rounding boundary is 5. A maximum divided by its rounded peak/4 scale stays below 5. Very small groups clamped to the minimum scale also satisfy the bound. Thus the larger of the two decoded peaks is at most 108, with a rotation bound of 432.

The implementation clamps the E4M3 factor to at least 1/64. The generic backward multiplier of 32 on the forward outer scale of 1/16 gives a minimum effective scale of 1/32. Using 0.25 instead lowers it to 1/256. The original forward decode still uses 1/16. The new outer scale is applied to both fitting and consumption by the GEMM. There is no new reduction or calibration step.

## Checks

The [CuTe DSL implementation](../../../../../../benchmarks/dense_down_source.py) keeps the existing 128-thread joint grid. For the recomputed variants a CTA loads a 64 by 32 tile of BF16 pairs in 8 by 8 blocks, evaluates SiTU in FP32, applies signs, and exchanges the tile through 8 KiB of shared memory. The original derivative already needs this BF16 save. Rebuilding the activation eliminates the need to retain 5.625 MiB of packed activations and scales per block at this shape. It increases logical reads for that operand from 5.625 MiB to 40 MiB. This accounting does not measure peak allocation or DRAM traffic.

[Training and replay](../../../../../../benchmarks/masked_down_source.py) compare all 25 sampled updates with MXFP8 backward under the same NVFP4 forward, using the [earlier protocol](../trace/protocol.md). Controls must reproduce every training record. The isolated variants must preserve the other raw hidden gradients, tied embedding gradient, initial forward values and random stream. The full variant is checked against the earlier original-X-and-weights variant. Independent runs measure learning through step 1,500. The unmodified control is verified through 105 updates and two evaluations per seed before reusing its archived scores. All late medians use 11 sampled steps from 384 through 1,500 across three seeds.

[Timings](../../../../../../benchmarks/compare_down_source.py) use the archived D512 schedules, separate compiled forward and backward CUDA graphs, changing-input replay and CUDA events. Each pair uses ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four seconds between groups. Each sample times 32 forward replays then 32 backward replays. The sum reports those two phases per call. Each candidate has a paired NVFP4 control and the order reverses across groups and GPUs. The MXFP8 comparison uses the same dense shape. These isolated times exclude optimization, graph construction and the rest of the model.

The [direct comparison](../../../../../../benchmarks/qualify_down_source.py) compares reconstruction at the original scale against MXFP8. It uses the same orders, reversing the labels on GPU 1. Each timed sample contains 16 consecutive forward/backward pairs with an event between phases. Each group speed is the ratio of the two medians. Report the median of four group ratios per GPU. The two timing protocols exercise different reuse distances. Compare times within a protocol.

## Local operand check

The [operand probe](../../../../../../benchmarks/measure_down_operands.py) runs the same NVFP4 training trajectory. It verifies all 1,500 training records. At initialization and after 384, 756, 1,128 and 1,500 updates it evaluates one fixed validation batch per seed in eager mode, records the input and incoming derivative at each SiTU block, and recomputes the local products without changing the optimizer. The next training replay restores the original RNG. This probe uses a separate, fixed stream for the signs and rounding draws. It complements the compiled training comparisons.

For each block, let Y be the incoming BF16 gradient, Z the FP32 activation reconstructed from the saved BF16 preactivations, and Z₀ the FP32 SiTU value from a fresh FP32 gate/up projection on the original BF16 inputs and weights. Use the same Y throughout. All reference matrix products use FP32 with TF32 disabled.

- The preactivation contribution compares YᵀZ to YᵀZ₀. It includes forward quantization, gate/up arithmetic and BF16 saving.
- The local reference YᵀZ holds those forward values fixed. Apply the same signed orthogonal transform along the token dimension of both operands. Decode actual E2M1 values and E4M3 scales from each variant and substitute one side at a time. This isolates the incoming gradient and activation packing contributions. The two changes can interact.
- The arithmetic check compares the actual NVFP4 product and BF16 result to a FP32 product of both decoded operands. The total compares that same actual result to YᵀZ₀. All ratios divide by the norm of the corresponding reference. These are local derivative comparisons. No MXFP8 reference or optimizer is involved in their calculation.

## Complete training updates

The [update harness](../../../../../../benchmarks/compare_down_updates.py) interleaves four compiled training graphs on each board. Seed 741 runs 12 warmup steps and 16 windows of 32 updates per graph. The order preserves the same balancing pattern for every pair, with four seconds between groups. Require each graph to reproduce its archived loss, accuracy and gradient norm history through step 524. GPU 0 runs AdamW and GPU 1 runs grouped Muon plus AdamW. This uses the schedules from the numerical study. It does not add the separate experimental Inductor scale-rounding pass.

The wall measurement includes advancing each training window and reading the window metrics. Validation and graph construction stay outside. Group speeds use control median wall time divided by variant median wall time. The update harness summarizes them as the reciprocal of the median inverse speed. Setup reports incremental memory while the other graphs remain allocated. Ordering and allocator reuse affect those numbers.

## Reproduction

Use the [HOME environment](../../../../masked_e128/protocol.md) and an empty directory. GPU 0 runs AdamW and GPU 1 runs Muon plus AdamW. Reverse the timing order on GPU 1.

```bash
export out="$(mktemp -d)"
run_down_study() {
    export CUDA_VISIBLE_DEVICES="$1"
    python -P -m benchmarks.masked_down_source "$2" "$out" --replay &&
    python -P -m benchmarks.masked_down_source "$2" "$out" &&
    python -P -m benchmarks.compare_down_source "$out/gpu$1.json" ${3:+"$3"} &&
    python -P -m benchmarks.qualify_down_source "$out/qualify$1.json" ${3:+"$3"} &&
    python -P -m benchmarks.measure_down_operands "$2" "$out" &&
    python -P -m benchmarks.compare_down_updates "$2" "$out" "$out/update$1.json"
}
run_down_study 0 adamw &
first=$!
run_down_study 1 muon --reverse &
second=$!
wait "$first" && wait "$second" || exit 1
python -P -m benchmarks.report_partner_source --down --root "$out"
CUDA_VISIBLE_DEVICES=0 python -P -m pytest -q tests/test_dense_down_source.py
```
