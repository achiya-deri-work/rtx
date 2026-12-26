# Packed inference for the 331M bidirectional encoder

**NVFP4 reached 1.092–1.204× packed MXFP8 and 1.193–1.622× BF16.** All 64 timing groups favored NVFP4. The frozen model held **179.5 MiB** of parameters and buffers versus 327.1 MiB for MXFP8 and 632.3 MiB for BF16. Graph memory and workspace are separate.

[Protocol and reproduction](protocol.md) · [Paired timings and quality](paired.csv) · [First calls](setup.csv) · [Trial counts](trials.csv) · [Router setup](stages.csv)

## Throughput and accuracy

The [eight-block encoder](../README.md) has 128 routed H128 experts, top four, one H512 shared expert and D768 attention. Each row uses the same NVFP4-trained weights at update 1,500 in all formats. AdamW ran on HOME RTX 5090 GPU 0 and Muon plus AdamW on GPU 1. Use comparisons within a row. Only one training seed per optimizer was exported.

Times are p50 milliseconds for complete inference through logits at length 512. Speeds use the median of four paired ratios. Loss and accuracy deltas compare NVFP4 with MXFP8 on 78,848 masked targets. Positive loss and negative accuracy deltas are worse.

| Checkpoint | Batch | NVFP4 ms | MXFP8 ms | vs MXFP8 | vs BF16 | Δ loss | Δ accuracy, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 1 | 1.996 | 2.235 | 1.120× | 1.209× | +0.00016 | −0.044 |
| AdamW | 8 | 3.405 | 3.941 | 1.157× | 1.464× | +0.00058 | −0.114 |
| AdamW | 16 | 5.061 | 5.907 | 1.167× | 1.561× | +0.00027 | 0.000 |
| AdamW | 64 | 17.328 | 20.651 | 1.192× | 1.622× | +0.00072 | −0.036 |
| Muon + AdamW | 1 | 2.030 | 2.217 | 1.092× | 1.193× | +0.00270 | −0.152 |
| Muon + AdamW | 8 | 3.375 | 3.960 | 1.173× | 1.447× | +0.00229 | +0.001 |
| Muon + AdamW | 16 | 4.975 | 5.821 | 1.170× | 1.542× | +0.00215 | −0.126 |
| Muon + AdamW | 64 | 16.998 | 20.460 | 1.204× | 1.591× | +0.00226 | −0.090 |

NVFP4 raised loss in all eight comparisons. The effect was larger on the Muon checkpoint. These comparisons isolate changing inference format on fixed weights. They cannot explain the separate [fixed-token training gap](../../../tuned_encoders/README.md).

For 16, 32 and 64 samples, the routing test matched the corresponding training pool IDs and weights exactly at fixed router input. At smaller batch sizes the router solves over the real samples present. Every tested batch size matched the reference solver. The complete model can still change predictions with batch size. For example, the AdamW model's NVFP4 accuracy differed by 0.036 percentage points between batches 16 and 64. The comparison does not isolate a specific stage causing that difference.

All 24 compiled cases matched changing-input graph replay exactly. Eager and compiled execution differ. Relative logit L2 differences on the first batch ranged from 1.78% to 5.44% across the three formats. The reported quality is for compiled inference.

## Cost of preparing the model

Each GPU logged 648 successful trials. Packed MXFP8 projection searches accounted for 512 trials and 165–167 seconds of compilation. NVFP4 first calls totaled 84–93 seconds across the four shapes versus 212–214 seconds for MXFP8. With cached choices and a fresh process, the original NVFP4 path took 28–36 seconds versus 23–24 seconds for MXFP8. Each format ran first on one board. The cold figures depend on which other operations have already warmed compiler and driver caches.

## Sharing router code

Eight layers have independent routing data and conditional graphs. The experimental single-price E128 inference path now shares their three compiled Inductor functions on a matching device, stream, geometry and solver policy. Training keeps its original behavior. See [how to choose a batch size](../restart/layer/README.md#smaller-inference-batches).

In an isolated test with the compiler cache warm, calls to the stage compiler fell from 24 to three. Preparing all eight routers took 0.49–0.52 s with sharing and 3.45–3.87 s without it across batches 1 and 64 on both boards. The last seven routers took 37–46 ms combined with sharing. All replays matched independent execution on changing inputs.

In the complete trained model, sharing saved 12.29–12.96 seconds per format over four eager first calls in a new process. Each process started with cached tuning results. Model construction and packing are separate. Both arrangements reproduced the original eager logits, layer plans, resident tensor sizes, journals and winners. The timing table above uses the original private graphs. Code sharing reduces first use. This comparison makes no claim about an additional steady-state speedup.

| Checkpoint | BF16 private → shared | MXFP8 private → shared | NVFP4 private → shared |
|---|---:|---:|---:|
| AdamW | 14.84 → 2.31 s | 23.63 → 10.76 s | 35.71 → 23.27 s |
| Muon + AdamW | 22.65 → 10.22 s | 24.33 → 11.37 s | 27.58 → 15.29 s |

GPU 0 processed NVFP4 first, while GPU 1 processed BF16 first. The first format pays common framework costs. Compare the two columns of each arrow within a row.
