# D512 O at 4K · TMA barriers, direct stores and backward order

Keep the 7,168-warp joint pack, warp-local store and dW-first backward. The training replay still misses 1.35× forward at one call. Repeated calls meet the threshold.

## GEMM startup

[32 schedules](screens.csv) per GPU cross two positions for the dependent grid wait, two ways of registering transfer bytes, two or three K128 stages, one or two loader warps allocated and stripe one or two. One warp issues TMA. All threads still wait for the pack before any global input reads. The late variant completes the CTA rendezvous before the dependency wait.

Each K stage transfers two 8,192-byte payloads and two 1,024-byte scale tiles. The experimental CuTe DSL 4.9 lowering supplies 18,432 bytes once at producer commit and disables the individual byte updates. [Disassembly](code.csv) shows the compiler already makes this transformation. For each of 16 matched pairs, the two variants have identical machine instruction bytes, four combined arrivals in PTX, and zero standalone byte increments. Moving the dependency wait does change the instruction ordering, verified by the position of ACQBULK relative to BAR.SYNC. The 32 schedules give eight instruction streams but 16 distinct combinations of instruction stream and launch geometry. Matching instructions alone would wrongly merge 288-thread and 320-thread launches.

## Backward order

The [fixed-order comparison](fixed.csv) holds the NVFP4 forward implementation fixed. All three backward paths use cooperative dX and 64×64 dW. Each has its own dynamic MXFP8 comparison. The columns are median times per call in microseconds and within-group speedups.

| GPU | Backward schedule | NV forward | NV backward | F vs MX | B vs MX | F+B vs MX |
|---|---|---:|---:|---:|---:|---:|
| 0 | dW first | 7.608 | 24.387 | 1.313× | 1.425× | 1.399× |
| 0 | dX first | 8.028 | 26.076 | 1.251× | 1.334× | 1.317× |
| 0 | Serial | 8.379 | 26.600 | 1.199× | 1.304× | 1.275× |
| 1 | dW first | 7.544 | 22.571 | 1.321× | 1.498× | 1.452× |
| 1 | dX first | 7.752 | 23.808 | 1.285× | 1.404× | 1.373× |
| 1 | Serial | 8.277 | 26.077 | 1.209× | 1.290× | 1.278× |

The [mixed-order experiment](mixed.csv) checks how much of this variation follows directly from the previous replay. Each sequence of 16 complete forward/backward pairs visits every ordered transition once, including self-transitions. After a warmup cycle, six cycles per slot across 32 slots give 192 individual observations per transition per device. All four arms use the same X, W and upstream gradient. The output, dX, dW and RNG state matched byte for byte across NVFP4 backward schedules on changed inputs before and after timing. Live allocation growth was zero.

| Preceding full pair | Next dW-first F on GPU 0, µs | Next dW-first F on GPU 1, µs |
|---|---:|---:|
| MXFP8 | 7.600 | 7.616 |
| NVFP4 dW first | 7.552 | 7.520 |
| NVFP4 dX first | 7.584 | 7.616 |
| NVFP4 serial | 7.648 | 7.616 |

The median range across predecessors is 0.096 µs on each card. That small range gives little support to an explanation based on the immediately preceding pair alone. The fixed-order experiment uses medians of twelve-replay averages, while the mixed experiment groups individual replays. It does not establish a driver or cache cause. The mixed rows are diagnostics only.

## Direct vector stores and independent comparisons

The second search puts the older direct vector store together with the current 7,168-warp packer. It permutes the source row on the W read and inverts the mapping in the final store address. This removes the shared BF16 exchange and avoids a separate transpose. The 24 alternatives use vectors of 4, 8 or 16 BF16 elements, scaling before or after conversion, two or three input stages and one or two allocated loader warps. Both cards selected the incumbent at eight calls. The one-call searches chose four elements on GPU 0 and eight on GPU 1.

[Paired measurements](paired.csv) use fresh compiled graphs on both GPUs. The final column compares directly against the registered NVFP4 kernel. The eight-call vector rows test the incumbent again because the search selected it.

| Search | GPU | Calls | F vs MX | B vs MX | F+B vs MX | F groups ≥1.35× | F vs registered NV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Barriers | 0 | 1 | 1.308× | 1.407× | 1.382× | 1/4 | 1.007× |
| Barriers | 1 | 1 | 1.298× | 1.485× | 1.443× | 0/4 | 1.006× |
| Barriers | 0 | 8 | 1.394× | 1.673× | 1.604× | 4/4 | 1.001× |
| Barriers | 1 | 8 | 1.384× | 1.676× | 1.603× | 4/4 | 0.997× |
| Vectors | 0 | 1 | 1.269× | 1.408× | 1.368× | 0/4 | 0.993× |
| Vectors | 1 | 1 | 1.314× | 1.486× | 1.445× | 0/4 | 0.983× |
| Vectors | 0 | 8 | 1.390× | 1.674× | 1.606× | 4/4 | 1.002× |
| Vectors | 1 | 8 | 1.381× | 1.676× | 1.603× | 4/4 | 0.996× |

All 32 selected backward groups passed 1.20×. Only one of 16 single-call forward groups passed. The sub-percent direct barrier gains leave F+B flat or slightly slower. No schedule was promoted.

## Reproduction

Both screens consumed fresh BF16 X[4096,512] and W[512,512] and preserved 4/6 fits, BF16 saves and stochastic backward. Screens checked output, gradients and RNG advancement on two draws. Independent pairs checked four draws. Select by median forward time with backward traffic per depth after four warmups and 16 randomized samples. Use 12 replays per sample, four groups in ABBABAAB, BAABABBA, BAABABBA, ABBABAAB order with four-second gaps, and reversed sides on GPU 1. Report reciprocal median of the four candidate/base latency ratios. Fixed and paired tails describe sample averages. All durations exclude the surrounding model and optimizer.

With Torch 2.15.0+cu132 and CuTe DSL 4.9.0, use idle HOME GPUs and a new output folder. The report command without a folder verifies the checked-in measurements offline.

```bash
set -eu
out=$(mktemp -d)
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3
export TORCHINDUCTOR_COMPILE_THREADS=3 MAX_JOBS=2
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES="$i"
    rev=()
    if [ "$i" = 1 ]; then rev=(--reverse); fi
    for variant in commit vectors; do
        prefix=""
        if [ "$variant" = vectors ]; then prefix=vectors; fi
        screen="$out/${prefix}screen$i.json"
        python -P -m "benchmarks.probe_projection_$variant" "$screen" "${rev[@]}"
        python -P -m "benchmarks.probe_projection_$variant" "$out/${prefix}pair$i.json" --screen "$screen" "${rev[@]}"
    done
    python -P -m benchmarks.probe_projection_history "$out/history$i.json" "${rev[@]}"
done
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.inspect_projection_commit "$out/disasm"
cp "$out/disasm/resources.json" "$out/"
python -P -m benchmarks.report_projection_commit "$out"
python -P -m pytest -q tests/test_projection_commit.py
```
