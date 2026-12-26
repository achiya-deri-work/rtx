# Dense and small-bank rounding protocol

Run from the RTX checkout with Torch 2.15.0+cu132, CuTe DSL 4.9, CUDA Toolkit 13.2, a compatible C++ compiler and Ninja. The study requires HOME SM120 devices and the same TinyStories bytes as the [D512 study](../README.md). OUT must be a new directory. Run each board's commands sequentially, then audit the results once both boards finish.

```bash
export PYTHONPATH="$PWD" CUDA_HOME=/usr/local/cuda-13.2
export MAX_JOBS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.compare_d512_native 32 "$OUT" situ qkv out
python -m benchmarks.compare_d512_native 32 "$OUT" qkv --stripe
python -m benchmarks.train_d512_native 32 "$OUT/model32.json"
python -m benchmarks.train_d512_native 32 "$OUT/clock32.json" --audit-run "$OUT/model32.json"
python -m benchmarks.compare_situ_seed_banks "$OUT" 0 5

export CUDA_VISIBLE_DEVICES=1
for size in 8 16; do
    python -m benchmarks.compare_d512_native "$size" "$OUT" situ qkv out
    python -m benchmarks.train_d512_native "$size" "$OUT/model$size.json"
done
python -m benchmarks.train_d512_native 8 "$OUT/clock8.json" --audit-run "$OUT/model8.json"
python -m benchmarks.compare_situ_seed_banks "$OUT" 5 0 --reverse
python -m benchmarks.report_d512_native "$OUT"
```

## Fixed controls

* Use the archived [8K ordered embedding](../ordered/lt/d512-m8-1.json), [16K fused QKV](../rotary/lt/d512-m16-1.json) and [32K striped QKV](../stripes/lt/d512-m32-0.json) schedules. The additional 32K QKV comparison uses the [older raster](../rotary/lt/d512-m32-0.json). Models have 16 blocks, 48,385,024 parameters, D512, eight heads, sequence length 512 and H1280 SiTU. The 8K and 16K models use seed 714 on GPU 1. The 32K model uses seed 713 on GPU 0. Comparisons between token budgets change at least the batching, and at 32K also the seed and GPU.
* Keep RMS prenorm, QK normalization, compact FP32 RoPE, BF16 causal attention, tied embeddings and the same SiTU gate. Both directions of QKV, O, gate/up and down use the named format. Both arms use FP32 masters, clipping at 1, the same five-iteration Muon solver for the hidden projections, AdamW for remaining parameters and learning rate 0.0003. Solver selection is shared within a process. Compare output, all gradients, RNG and end state in like-precision checks.
* The 8K and 4K E32 expert comparisons use the [existing schedules](../../../../../../../../../benchmarks/compare_situ_one_pass.py), dynamic weight scans and square scales in both NVFP4 arms. The reference uses MXFP8 in both directions. All include route gradients, activation, input and parameter gradients with complete balanced permutations. The isolated bank has no router or shared expert.
* Use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Reverse labels on GPU 1. For isolated forward, backward and joint times, use separate captured graphs per phase, 24 replays per sample, four samples per arm per group. Divide each group's median reference latency by the median candidate latency and take the reciprocal of the median inverse ratio. Each group must meet each phase target.
* For end-to-end training, use five setup steps per arm. Compare the NVFP4 pair on updates 6–53 with three steps per sample. Both must reproduce the archived initial weights, plans, 53 metric triplets, final parameters, FP32 optimizer state and RNG digests. Verify the MXFP8 arm against its own archive through 53. Compare inline NVFP4 against MXFP8 on updates 54–309 with 16 steps per sample. Report the median of the four group ratios and their minimum. All arms include training input copies, loss, metrics, backward, optimizer and weight refresh. Validation, console output and compilation are excluded. Warm peaks are incremental allocator measurements from the existing harness. Setup times depend on cache state and exclude building the small CUDA extension.
* Historically the dense harness followed a chain of research file hashes to obtain the initial weight digest. That chain rejects later working trees. This harness compares the original batch study's initial digest directly to the selected 53-step reference and verifies the actual replay. It leaves the historical checks and artifacts unchanged.
* For instrumented repeats, collect external CUDA events at phase boundaries inside the same graph. Sample the last update of each 16-step interval and require all 309 scores, final state and generator digests to equal the corresponding uninstrumented run in each format.

## Implementation boundary

The native study compiles [one CUDA helper](../../../../../../../../../benchmarks/situ_native_draw.cu) explicitly before graph capture. It locks the default generator when reserving the same counter increment as contiguous FP32 rand. A small kernel unpacks the graph-safe seed and offset and materializes just the 512 signs when needed. CuTe recovers the correct thread, packet and output lane for each original scale index. It applies the ATen conversion of a rounded 1.0 to zero. The code targets the tested Torch build. It depends on private ATen and Inductor interfaces and does not alter default dispatch.

The routed comparison retains the [original Inductor seed pass](../../../../../../../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/README.md). Native and Inductor random streams differ. Each test compares its candidate with a control using its own original lowering.
