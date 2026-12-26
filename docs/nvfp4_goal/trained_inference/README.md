# Trained NVFP4 inference on two HOME RTX 5090s

**Larger-model follow-up.** [Twelve dense and routed checkpoints](transfer/README.md) showed no consistent gain from offline fitting. The results below describe only the original D512 study.

[Protocol](protocol.md) · [Held-out means](means.csv) · [Per-checkpoint scores](scores.csv) · [Paired timings](paired.csv) · [Setup and reload](startup.csv)

**Calibrating the packed NVFP4 projection weights once improved validation loss on all four checkpoints.** It retained the throughput of ordinary packed NVFP4 to within 1.5% on both GPUs. The best evidence supports projection calibration alone. Keep it experimental until it has been tested beyond the 18.23M-parameter model.

### Direct confirmation

| Batch × length | Dynamic NVFP4 → packed NVFP4 speedup | Calibrated NVFP4 vs packed MXFP8 | Calibrated NVFP4 µs | Packed MXFP8 µs |
|---|---:|---:|---:|---:|
| 1 × 128 | 1.414× / 1.417× | 1.099× / 1.174× | 198 / 191 | 217 / 224 |
| 1 × 512 | 1.337× / 1.356× | 1.123× / 1.139× | 228 / 218 | 256 / 249 |
| 8 × 512 | 1.124× / 1.123× | 1.125× / 1.164× | 663 / 635 | 746 / 739 |

Each cell shows GPU 0 / GPU 1. The [second interleaved run](confirm.csv) reversed both shape order and timing labels from the original run. The first comparison freezes both the NVFP4 SiTU and projection weights. The second changes only projection precision, keeping SiTU packed in NVFP4. All 24 groups per comparison favored the packed NVFP4 path. The calibrated runs use identical inference operators and storage to ordinary packed NVFP4. Calibration changes the stored codes and scales. [GPU 0](confirm0.json) · [GPU 1](confirm1.json)

### Where the time goes

The timed path starts with GPU-resident token IDs and ends with the full vocabulary logits. It includes BF16 attention, RoPE, QK and residual RMSNorm, all six SiTU blocks and the tied output head. The first three columns of timings below share NVFP4 SiTU. BF16 throughout also replaces SiTU. Times are median microseconds per complete CUDA Graph replay, GPU 0 / GPU 1. The NVFP4 and MXFP8 times use the same pair. Speedups use medians of four within-group time ratios.

| Batch × length | Frozen NVFP4 | Packed MXFP8 | BF16 projections | BF16 throughout | NVFP4 vs MXFP8 | NVFP4 vs BF16 throughout |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 128 | 198 / 193 | 218 / 227 | 204 / 199 | 209 / 203 | 1.102× / 1.174× | 1.054× / 1.057× |
| 1 × 512 | 231 / 219 | 257 / 249 | 256 / 249 | 300 / 290 | 1.111× / 1.137× | 1.298× / 1.323× |
| 8 × 512 | 664 / 638 | 746 / 742 | 841 / 807 | 1,188 / 1,144 | 1.123× / 1.166× | 1.791× / 1.798× |

Timing used one NVFP4-trained checkpoint per board. At 4,096 tokens this is eight sequences, each of length 512. No KV cache, incremental decoding or sampling is measured. Median, p95 and p99 in the [paired results](paired.csv) describe 16 observations of 16 replays per side. The tails are descriptive. Raw [GPU 0](timing0.json) and [GPU 1](timing1.json) data include compiled held-out scores and individual timings.

### Does calibration help?

Each entry averages seeds 711 and 712 at step 2,800. The checkpoints share the same training and held-out streams across the two projection training policies. Validation uses 65,536 byte targets per model. The training recipes use NVFP4 SiTU in both cases. The full set of controls below uses eager execution.

| Inference policy | Loss, NVFP4-trained | Accuracy | Loss, MXFP8-trained | Accuracy |
|---|---:|---:|---:|---:|
| Original packed NVFP4 | 0.79670 | 75.497% | 0.79281 | 75.655% |
| Weight-only scale search | 0.79672 | 75.539% | 0.79234 | 75.688% |
| Calibrated NVFP4 projections | 0.79590 | 75.565% | 0.79141 | 75.654% |
| Packed MXFP8 projections | 0.79358 | 75.670% | 0.78863 | 75.751% |
| BF16 projections | 0.79267 | 75.634% | 0.78827 | 75.784% |
| BF16 throughout | 0.79066 | 75.719% | 0.78541 | 75.885% |

The [offline fit](../../../benchmarks/eden_weight_fit.py) takes 32,768 calibration tokens from training. Instead of minimizing weight error alone, it picks static NVFP4 codes and scales that reduce error in the product with quantized inputs. The frozen runtime sees the usual packed format. On the first held-out batch, relative projection L2 across the twelve projections fell from 9.47–9.67% to 7.11–7.21%. The calibration improved loss on all four checkpoints, though accuracy varied. The offline fit took 0.199–0.203 seconds per model after packing, plus 0.028–0.030 seconds collecting activations. These measurements ran after the weight-only search had initialized the fitting code.

### Compiled execution

Compiled and eager logits can differ even for BF16. We checked each compiled graph against its own compiled callable using changed inputs, then checked it again after interleaving. The compiled dynamic and frozen NVFP4 models produced identical logits for all 32 full validation batches tested on the NVFP4-trained pair. Fresh-process cache reuse also reproduced every cold eager logit hash.

| Compiled NVFP4 policy | Loss, NVFP4-trained | Accuracy | Loss, MXFP8-trained | Accuracy |
|---|---:|---:|---:|---:|
| Unmodified | 0.79718 | 75.481% | 0.79272 | 75.602% |
| Calibrate QKV and O | 0.79569 | 75.513% | 0.79143 | 75.703% |
| Calibrate SiTU only | 0.79774 | 75.517% | 0.79280 | 75.685% |
| Calibrate both | 0.79624 | 75.571% | 0.79169 | 75.664% |

For the NVFP4-trained pair, compiled MXFP8 projections reached 0.79341 and 75.655%. Projection calibration recovered 39.6% of this compiled loss gap. Accuracy remained 0.143 percentage points lower. Fitting SiTU as well did not improve mean loss over projection calibration alone on either training origin. The [SiTU follow-up](../../../benchmarks/fit_trained_situ.py) fits the interleaved gate and up weights to their original products, then fits down against the original BF16 SiTU hidden activation using the newly packed gate output. It keeps each layer's outer scales and row equalization. The fit uses the same training-only batches as projection calibration. The experiment is limited to two independent initializations and one model geometry. No inference or training default changed.

### Startup and persistence

The two NVFP4 models with and without projection calibration both have 11,251,248 bytes of parameters and buffers. Packed MXFP8 projections with NVFP4 SiTU have 14,200,752 bytes, and BF16 throughout has 37,252,608. The counts include the embedding once and exclude source weights, temporary workspace and graph pools.

The extensive policy allowed 64 trials or 180 seconds per context. The three shapes required 48 frozen NVFP4 observations and 384 MXFP8 observations per board. NVFP4 ran first and MXFP8 reused its frozen SiTU plans. The initial snapshot took 112–115 ms for NVFP4 and 159–160 ms for MXFP8. Search on the first 4,096-token call took 9.02–9.07 s and 47.19–49.12 s respectively. On fresh-process cache hits those calls still took 1.69–2.08 s and 0.78–0.95 s including runtime initialization. Each reload checked the winner fingerprints and unchanged trial logs. These are one-time costs after checkpoint verification, with empty RTX tuning directories for the initial search. They exclude data loading and process startup. [GPU 0 setup](setup0.json) · [GPU 1 setup](setup1.json) · [GPU 0 quality](quality0.json) · [GPU 1 quality](quality1.json) · [GPU 0 SiTU](situ0.json) · [GPU 1 SiTU](situ1.json)

### Reproduce

Use Torch 2.15.0+cu132, CuTe DSL 4.9 and the original [verified snapshot directory](../projection_direct/updates/README.md) as `snapshots`. The dataset and checkpoint tensors are local. The report can be regenerated from archived JSON alone using `python -m benchmarks.report_trained_eden`. To rerun the experiment from the repository root, use a fresh directory. The [setup](../../../benchmarks/trained_eden_inference.py), [quality evaluation](../../../benchmarks/evaluate_trained_eden.py), [timing](../../../benchmarks/profile_trained_eden.py) and [confirmation](../../../benchmarks/confirm_trained_inference.py) run as separate processes.

```bash
out=$(mktemp -d)
for g in 0 1; do
  (
    set -e
    export CUDA_VISIBLE_DEVICES=$g CUBLAS_WORKSPACE_CONFIG=:4096:8
    for task in trained_eden_inference evaluate_trained_eden profile_trained_eden fit_trained_situ confirm_trained_inference; do
      python -m "benchmarks.$task" "$snapshots" "$out/cache$g" --shard "$g" --out "$out"
    done
  ) &
done
wait
python -m benchmarks.report_trained_eden --root "$out"
python -m pytest -q tests/test_eden_weight_fit.py tests/test_eden_inference.py
```
