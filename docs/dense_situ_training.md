# Dense SiTU-GLU training on SM120

The current schedules combine [native scale loads and ping-pong scheduling](dense_situ_pingpong.md) with [joint reductions](dense_situ_peaks.md). See the [matched training study](dense_situ_peaks_training.md) for the latest convergence check. The timings below describe the earlier implementation before the [backward optimization pass](dense_situ_backward.md).

Use **current 1×16 scales with 4/6 selection and MS-EDEN gradients** for the experimental dense path. The production `NVFP4MLP` keeps its MXFP8 backward. These experiments only change the dense feed-forward block. The [original design and square comparison](situ_eden_fused.md) cover the quantization rules, saved tensors and rotation pairing.

```python
from rtx.experimental_situ_eden import situ_eden
from rtx.autotune.situ_eden import tune_situ_eden

# Contiguous CUDA BF16. Flattened tokens M, K, H and O must be multiples of 128.
# x [..., K], gate_up [2H, K], down [O, H].
y = situ_eden(x, gate_up, down)

# Optional once per shape before torch.compile or capture.
result = tune_situ_eden(x, gate_up, down, output_dir="tuning/situ", max_trials=9)
y = situ_eden(x, gate_up, down, schedule=result.config)
```

The default uses 16 MMA warps in each fused GEMM. During the down input-gradient GEMM, the first pass through the epilogue computes both SiTU derivatives. It saves the up derivative times the scaled incoming gradient in the old accumulator registers while the gate gradient goes through two rotations. This avoids a second read of gate/up and a second evaluation of the nonlinearities. The dX operands now use the native scale layout, enabling the ping-pong dense GEMM with a per-row factor that restores the input equalizer. The packed partners still come from the quantized forward. BF16 preactivations remain live until backward.

## Compiled MLP timing

RTX 5090, Torch 2.15.0+cu132, CuTe DSL 4.9. Times in µs for a single dense layer, including packing, RNG and scale finalization. The MXFP8 control uses the existing NVFP4 regional 4/6 forward, BF16 hidden and recomputation. The speedup includes all these differences. Model attention, optimizer and norms are outside these timings.

| Tokens × K × H | Tuned F | Tuned B | Tuned F+B | MXFP8 control F+B | Speedup vs MXFP8 control | Speedup vs original 1×16 |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 × 768 × 256 | 34.7 | 123.9 | 158.5 | 202.7 | 1.279× | 1.074× |
| 4,096 × 512 × 1,280 | 80.3 | 202.8 | 283.2 | 340.3 | 1.202× | 1.109× |
| 8,192 × 768 × 1,536 | 179.3 | 423.8 | 603.2 | 897.7 | 1.488× | 1.128× |
| 8,192 × 1,024 × 2,560 | 329.3 | 718.5 | 1,048.4 | 1,422.6 | 1.357× | 1.122× |

[Raw event samples and gradient checks](dense_situ_timing.json) use fullgraph Inductor with explicit CUDA Graphs. Each pair runs ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps after warmup. Columns use independent medians of 16 timings from the MXFP8 pair. Each speedup uses its own paired medians. Each of the four groups favored the tuned layer over both baselines for every shape. On the narrowest case backward alone still trailed MXFP8 at 123.9 versus 120.8 µs. Always replay a fresh forward before backward because compiled backward can reuse saved storage.

## Scheduling and scaling

The [RTX search](../rtx/autotune/situ_eden.py) measures an eager CUDA Graph of all three gradients and the forward. The compiled comparisons above independently check its picks. The search varies gate and adjoint warp counts, register reuse, dX restoration and shared-memory layout. All 36 trials passed matched-RNG checks against the original schedule. Maximum relative L2 difference was 0.000015. The initial nine trials per shape took 6.6–7.1 seconds each excluding the first reference build. Cache hits reused the schedules with zero new trials. The current code defers building the reference until a trial actually runs, including that cost in a fresh search.

All winners kept register reuse and row restoration. The XOR layout won three searches, with padding winning at width 1,024. Compiled gains over the optimized default ranged from zero to 0.8%. Skip tuning for a short run.

[Scale and schedule measurements](dense_situ_schedules.json) include a second RTX 5090 check of 256-thread scale finalization with up to 8,192 CTAs versus 128 threads and 1,024 CTAs. The larger launch reduced one isolated 8,192 × 3,072 scale pass from 5.76 to 4.96 µs with identical codes. Whole-layer differences stayed within 0.4%. The larger launch remains a manual `SiTUSchedule(wide_round=True)` option outside the search. Gradients always use current corrected maxima and stochastic scale rounding.

`DelayedSiTU(x, gate_up, down)` seeds one module per layer from a representative training input. Call it with the same three arguments on subsequent steps. Its FP32 buffer tracks the prior peaks of equalized X and both weights. Every training call collects fresh peaks during packing, limits decreases to a factor of two and holds on an all-zero tensor. Evaluation freezes the buffer. Save its state with the model. Only those three forward outer scales are delayed. Local 4/6 selection and the row equalizer stay current.

Delayed scaling cost 0.4–5.4% across the panel. When every 32nd token suddenly grew 12×, delayed output relative L2 error against FP32 was 25.4–26.7% versus 22.2–22.7% with current scaling. Even current scaling gave gate weight-gradient errors of 36.6–45.2% on this stress test. The ordinary Gaussian draws gave 21.4% output error and roughly 23–26% gradient errors. The learning test below measures how the model handles these errors.

## Matched TinyStories learning check

The [training harness](../benchmarks/train_dense_situ.py) uses a six-layer, 18,233,088-parameter causal byte decoder with width 512, eight heads, gated width 1,280, RoPE and tied embeddings. All layers use SiTU-GLU with caps 4 and 25. Only the feed-forward recipe varies. All runs use BF16 model weights, FP32 masters and fused AdamW at a constant 0.0003 with betas (0.9, 0.95), weight decay 0.1 and gradient clipping at 1. The EDEN runs use the optimized default, including padded scratch and ordinary scale launches.

Each step consumes 8 sequences of 512 targets. Training reads consecutive windows from the start of one TinyStories shard. Validation reads a fixed, disjoint tail of 65,536 targets every 100 steps. Native evaluation uses the training forward with delayed history frozen. Common evaluation switches all feed-forward blocks to BF16. Per-seed initial weight hashes and the complete token hashes match across the four arms. Seeds 711, 712 and 713 vary initialization and RNG, with shared data order.

The [600-step pilot](dense_situ_training.json) gave mean native validation losses of 1.09483 for BF16, 1.09282 for MXFP8 backward, 1.09691 for current MS-EDEN and 1.09534 for delayed MS-EDEN. The longer study starts over with the same seeds and data prefix.

[All 12 extended runs](dense_situ_training_3000.json) reached 3,000 updates or 12,288,000 training targets per run. The last-five columns average the evaluations at steps 2,600 through 3,000 inclusive over all three seeds.

| Feed-forward recipe | Final native loss | Final accuracy | Last-five loss | Last-five accuracy | Last-five common loss |
|---|---:|---:|---:|---:|---:|
| BF16 | 0.92632 | 71.674% | 0.89576 | 72.423% | 0.89576 |
| NVFP4 forward, MXFP8 backward | 0.93218 | 71.500% | 0.90014 | 72.291% | 0.89870 |
| NVFP4 both ways, current | 0.92455 | 71.716% | 0.89657 | 72.423% | 0.89497 |
| NVFP4 both ways, delayed forward | 0.92545 | 71.667% | 0.89500 | 72.448% | 0.89349 |

The current recipe finished 0.00177 below BF16 on loss and averaged 0.00081 above BF16 over the last five evaluations. The seed-level final differences change sign. The five evaluations use the same holdout and are correlated. The 600-step pilot and extended run also have small differences at matched steps despite identical starting weights and token prefixes. Treat this as evidence for similar short-run learning on this decoder. Larger models, longer schedules and other data distributions remain open.

## Reproduction

```sh
python -m pytest -q tests/test_situ_eden.py tests/test_situ_square.py tests/test_situ_ms_eden.py
python -m benchmarks.compare_fused_situ_eden timing.json --search-dir tuning/situ
python -m benchmarks.compare_fused_situ_eden rounding.json --rounding timing.json
for mode in bf16 mx eden delayed
do
    python -m benchmarks.train_dense_situ "$mode" runs/dense_situ --steps 3000
done
```

The training command expects `training_data/tinystories-train-00000.byte_tokens.npy` or a matching array passed with `--tokens`. Every arm writes one JSON file per seed. Use separate directories for different training lengths.
