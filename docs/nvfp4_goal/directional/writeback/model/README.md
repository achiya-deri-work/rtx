# Optimizer-owned SiTU expert weights on the E128 decoder

All eight paired groups favored moving routed weight packing into the optimizer. The benefit was smaller than in the standalone layer. Each 32K decoder layer packs the same number of weights per update as the 8K layer test while processing four times as many tokens. Four layers each saving roughly 70 microseconds would save 0.28 ms on a 26–28 ms update. That estimate explains the scale of the gain, without attributing the exact savings to individual kernels.

Complete training wall time includes gradient clipping, optimizer updates and metrics readback. Each cell gives the median milliseconds per update over 16 windows of 100 updates. Ratios use the median of four paired group ratios. Rates use the mean wall time of all timed windows. Compilation, scoring, console logging and checkpoints are excluded.

| Optimizer | MXFP8 ms | Fresh NVFP4 ms | Packed NVFP4 ms | Packed vs MXFP8 | Packed vs fresh | Packed targets/s |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 35.407 | 26.014 | 25.735 | 1.3747× | 1.0102× | 1,271,205 |
| Muon | 37.299 | 27.994 | 27.619 | 1.3492× | 1.0142× | 1,184,898 |

All 12,800 training records and 128 native validations matched their respective archived references exactly. This includes the two packed runs through step 3,000 and the four control runs through step 1,700. The range flags stayed clear. The timing establishes whole-model training throughput. It does not independently qualify each forward and backward phase.

[Timing groups and percentiles](timing.csv) · [AdamW observations](adamw711.json) · [Muon observations](muon711.json)

The [subsequent restart experiment](../restart/README.md) checks every replay, recovers upper-range failures and tests checkpoint restore on a second captured graph. It also reports matched evaluation precision changes.

## What changed

The [training adapter](../../../../../benchmarks/situ_packed_decoder.py) gives the optimizer ownership of all eight routed weight banks. Each step updates FP32 masters and writes two NVFP4 layouts directly from the updated tile using [AdamW](../README.md) or the [last application of five-step Muon](../muon/README.md). The values round to BF16 on chip. The kernel performs directional 4/6 fits and records the next peak. Both layouts live through the next backward. The first step uses weights packed during initialization.

Autograd sees eight expanded BF16 leaves backed by one scalar each. Their gradients have the full shape and contiguous storage. The shared expert still consumes the same input codes, and the modified input scan only computes input and shared weight statistics. Current gradient and activation preparation remains in backward. The full graph keeps the existing paired panel schedule. The [standalone ordering pass](../order/README.md) applies only to the 8K routed benchmark.

## Memory

The 150,994,944 routed values take 288 MiB in BF16. Their two NVFP4 payloads and scales total 162 MiB. With FP32 masters and gradient precision unchanged, the expected persistent saving before metadata is 126 MiB.

| Optimizer | Fresh NVFP4 | Packed NVFP4 | Difference |
|---|---:|---:|---:|
| AdamW | 2,729.1 MiB | 2,605.1 MiB | −124.0 MiB |
| Muon | 2,042.6 MiB | 1,916.7 MiB | −125.9 MiB |

These are changes in PyTorch allocated memory from just before each model construction through the 100th training update. The common token stream is allocated beforehand. All three models coexist, with the packed model built first. Allocator reuse and setup order can affect the figures. They measure live storage at one boundary and do not establish peak memory savings.

## Scope

The [protocol](protocol.md) uses one seed per optimizer on the original RTX 5090s. Each model has four layers, width 768, sequence length 512, batch 64, 128 routed H128 experts with top four routing, and a shared H512 expert. All arms use the fused router, equivalent shared reductions and BF16 attention. Full MXFP8 uses all six routed GEMMs in MXFP8. Both NVFP4 arms use NVFP4 in both directions. Independent code paths match their own archived numerical references. Fresh and delayed scales can give different trajectories. See the [three-seed learning results](../learning/README.md).

The packed trainer is a benchmark with static shapes. Its autograd leaves do not contain model weights. Ordinary state dictionaries will omit the actual routed weights. Saving and restoring the master, optimizer, scale history and RNG, rebuilding the layouts, accumulation, skipped steps and automatic range recovery are outside this test. Keep the public training path unchanged.

## Reproduction

Use the [same environment, devices and corpus](../../method.md). The [driver](../../../../../benchmarks/compare_situ_packed_decoder.py) reads the archived training references and rejects existing output files. The [audit](../../../../../benchmarks/report_situ_packed_decoder.py) verifies signatures, training records, validation results, pairing and graph rewrite counts.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_packed_decoder adamw "$out/adamw711.json" &
adam=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_packed_decoder muon "$out/muon711.json" &
muon=$!
wait "$adam" && wait "$muon" || exit 1
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_packed_decoder "$out"
```
