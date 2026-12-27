# Optimizer-owned weights on two RTX 5090s

[API and correctness checks](packed_training.md) · [Trial data](packed_training_qualification.json.gz) · [Report generator](../benchmarks/packed_training_report.py)

## P2 – Schedule selection

We timed 36 distinct layer problems across two SM120 boards with PyTorch 2.15.0+cu132. The [panel](../benchmarks/qualify_packed_search.py) includes square and QKV-width linears, MXFP8 and hybrid MLPs, and routed expert banks. It spans D512–2048, 4,096–32,768 tokens, E32/64/128 and H128/256 for experts. The sample is stratified and small. In particular, each expert count appears with a limited set of token counts and recipes.

For each problem we ran the search with quick, balanced, thorough and extensive budgets. Each effort had a separate cache. The process reused compiled code and rotated effort order. The best of the four selected schedules on independent replays is the reference. This measures the cost of choosing a budget, without establishing a global optimum. The reference can itself be noisy.

Each of twelve rotated windows times three forward plus backward graph replays and three optimizer graph replays separately. The comparison uses the median of `A × (forward + backward) + update` for A = 1, 4, 8. These are **108 cost estimates from 36 workloads per effort**. They exclude router updates, gradient accumulation adds, clipping and host overhead. The optimizer uses nonzero gradients and zero LR so every schedule sees the same weights. Outputs must match across efforts and gradients must be finite. The [accumulation tests](../tests/test_packed_optimizer_parity.py) exercise real microbatches.

| Initial balanced search | Result |
|---|---:|
| Median fraction of best throughput | 99.88% |
| 10th percentile | 99.18% |
| Minimum | 92.89% |
| At least 95% | 105 / 108 |
| Same selected IDs on fresh-process cache replay | 36 / 36 |

The one workload below the floor was a hybrid 8192 × 512 × 512 linear. The two leading dW schedules tied on short isolated replays. The slower choice cost 6–7% of layer throughput. Replaying the cached schedules in another process reproduced the miss.

The updated search compares up to three candidates within 3.5% of the fastest isolated dW. It runs longer forward and reverse timing rounds. A linear with packed transposed weights and an input gradient runs dX alongside dW for this comparison. The other paths confirm dW by itself. The writer search now times publication into resident buffers. The training search tests raster and overlap together and no longer launches a second inference tuner for a training GEMM. Cached results from a smaller trial budget are reconsidered when more trials are requested.

We reran the two balanced workloads with close dW timings. The hybrid linear reached at least **99.0%** of the best observed throughput on each board, rounded to one decimal place. The MXFP8 MLP reached at least **96.4%**. All three fresh-process checks of the new choices matched. Combining the two original-board retests with the other 34 initial results gives 99.88% median, 99.18% at the 10th percentile and 96.37% minimum. This clears the 98% median and 95% tail goals with targeted retests. We did not rerun all 36 workloads after the change. The archive keeps the original panel and follow-ups separate.

In a D512, 8,192-token pilot, removing the nested tuner reduced MXFP8 linear startup from 13.50 to 8.05 seconds and MXFP8 MLP startup from 31.23 to 17.34 seconds. These are individual startup observations with compiler cache effects.

## P3 – Complete encoder updates

The [model benchmark](../benchmarks/packed_training_models.py) compares two ways of making weights available. Dynamic keeps real BF16 weights and packs them inside the layer. Packed runs `rtx.optim`, keeps just a gradient placeholder on the layer and publishes new operands at every update. The dynamic control uses the same fused AdamW or batched five-iteration Nesterov Muon math and the same logical expert and gate/up splits. It writes BF16 directly. Both use FP32 masters, momentum and moments, including AdamW on the remaining trainable parameters.

| Encoder | Width | Blocks | Gated width | Experts | Shared width | Tokens |
|---|---:|---:|---:|---:|---:|---:|
| dense512 | 512 | 8 | 1536 | – | – | 8192 |
| dense1024 | 1024 | 8 | 2560 | – | – | 8192 |
| moe303 | 768 | 8 | 256 | 60 | – | 15360 |
| e128 | 768 | 8 | 128 | 128 | 512 | 32768 |
| moe1b | 1024 | 12 | 256 | 100 | 256 | 12800 |

All are bidirectional masked byte encoders with RMSNorm, QK normalization, FP32 RoPE tables, 64-wide heads and the native MXFP8 attention core. Routing uses top four with per-sequence Sinkhorn and pooled assignment. E128 uses its specialized router. Each update repeats a seeded synthetic batch with 77 masked positions per 512-token sequence, a tied output embedding, cross-entropy and gradient clipping. Initialization uses a 0.02 standard deviation truncated at two standard deviations and depth-scaled output weights. The first loss must agree within 0.01. This measures performance and short-run finiteness. It cannot establish convergence.

* MXFP8 uses MXFP8 projections and feed-forward weights.
* Hybrid retains MXFP8 attention projections and uses NVFP4 forward and MXFP8 backward in the dense MLP or routed experts. Shared experts stay MXFP8.
* NVFP4 uses direct NVFP4 attention projections and NVFP4 SiTU in both directions. The attention core stays MXFP8.

Each comparison uses the same recipe for both sides. The last column changes recipes. It also changes activation and projection grouping where applicable. The earlier [E128 result](nvfp4_goal/masked_e128/depth8/README.md) used BF16 attention and paired SiTU recipes, so these ratios have a different interpretation.

We warmed the balanced packed search and dynamic MXFP8 projections and supported dense MLP tuners. Dynamic direct NVFP4 projections use a fixed prepack schedule and dynamic expert kernels use explicit schedules or defaults. Attention and routing policies stay fixed. The comparison is between these implementations, including their available scheduling choices. It does not isolate weight traffic alone.

Inductor compiles each complete block with static shapes and fullgraph enabled. A CUDA graph covers the model, loss, backward, gradient zeroing and clipping. A second graph covers matrix updates. The synchronized wall timer includes the remaining optimizer work and the Python step. Startup, validation, data transfer and checkpoints are outside the timing. Each paired run uses ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four seconds between groups. A is dynamic and B is packed. Each letter covers one update. Reported speedup is the ratio of their medians. For 1B the two models run separately on the same GPU to keep both FP32 state sets from competing for memory. Treat these six comparisons as lower confidence.


### Results

The screen ran while we refined the tie confirmation above. Earlier runs kept their original winners. All reported runs used the same FP32 optimizer state policy. The initial losses agreed within the benchmark tolerance and all measured endpoints were finite. The regression suites passed on the final working tree with 46 optimizer and parity tests and 34 NVFP4 MLP tests on PyTorch 2.15.0+cu132.

**The general rollout fails the performance criteria.** Across 24 paired comparisons the geometric mean was 1.060× overall and 1.081× for MoE. Including the six separate 1B measurements gives 1.057× and 1.068×, below 1.10× and 1.15×. Three comparisons fell below the 0.98× floor. They all used the 303M shape.

The three middle columns show packed throughput divided by dynamic throughput within each recipe. The last column compares the two packed recipes. Only D1024 AdamW cleared the 1.25× cross-recipe target. The full NVFP4 path gained at most 4.6% from prepacking in this panel.

| Encoder | Optimizer | MXFP8 | Hybrid | NVFP4 | Packed NVFP4 / MXFP8 |
|---|---|---:|---:|---:|---:|
| dense512 | AdamW | 1.050× | 1.129× | 1.020× | 1.217× |
| dense512 | Muon | 1.029× | 1.073× | 1.004× | 1.107× |
| dense1024 | AdamW | 1.022× | 1.083× | 1.029× | 1.437× |
| dense1024 | Muon | 1.006× | 1.042× | 1.006× | 1.193× |
| moe303 | AdamW | 0.962× | 0.892× | 1.017× | 1.110× |
| moe303 | Muon | 0.992× | 0.956× | 1.006× | 1.052× |
| e128 | AdamW | 1.365× | 1.323× | 1.045× | 1.233× |
| e128 | Muon | 1.270× | 1.230× | 1.033× | 1.167× |
| moe1b | AdamW | 1.134× | 1.043× | 0.995× | 1.055× |
| moe1b | Muon | 1.067× | 1.024× | 1.003× | 1.040× |

### Why the model decides the result

The event measurements below were collected after the synchronized wall-time windows. They show forward plus backward including zeroing and clipping, followed by optimizer and publication. Independent phase medians can differ from the end-to-end median.

| AdamW workload | Dynamic F+B ms | Packed F+B ms | Dynamic update ms | Packed update ms |
|---|---:|---:|---:|---:|
| 303M MXFP8 | 40.89 | 42.01 | 5.70 | 7.09 |
| 303M hybrid | 39.10 | 41.71 | 5.70 | 9.42 |
| E128 hybrid | 94.22 | 65.52 | 6.20 | 10.26 |
| E128 NVFP4 | 55.83 | 52.08 | 6.21 | 7.20 |
| 1B MXFP8, separate runs | 98.26 | 78.53 | 18.60 | 23.67 |
| 1B hybrid, separate runs | 97.83 | 78.02 | 18.61 | 33.25 |

Moving preparation to the optimizer pays when the layer saves more time than publication adds. E128 hybrid saves 28.70 ms during training compute and spends 4.06 ms more updating. On 303M hybrid both phases regress. All 16 dynamic update windows were faster than all 16 packed windows on that AdamW run. More accumulation can amortize publication, but the phase measurements give no evidence that it would fix the slower layer path there.

On D1024/H2560 the original default down projection failed before the first trial. Eight rows of 2,560 channels exceeded the cache of 64 BF16 values per thread. The default now uses uncached CTA ownership when necessary and retains the same eight-row scaling regions. Both optimizer runs completed. Explicit configurations keep their original validation.

Keep packing opt-in. For the 303M topology the next useful measurement would isolate each expert bank and the input and output projections at the same activation and weight shapes. A model-wide win on E128 alone cannot justify applying the same policy to E60.

## Reproduce

Use a clean results directory. The scripts resume completed cases from that directory. Set one visible SM120 per process. This example runs sequentially and assigns AdamW to GPU 0 and Muon to GPU 1. The two boards can also run independently. The search reports store timings and selected IDs for each effort. To confirm a workload without retuning, run the search command again with `--confirm --ids 1` on shard 1.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=2
out=$(mktemp -d)
for rank in 0 1; do
    export CUDA_VISIBLE_DEVICES=$rank
    python benchmarks/qualify_packed_search.py "$out/panel$rank" --shard "$rank"
    python benchmarks/qualify_packed_search.py "$out/panel$rank" --shard "$rank" --replay
    opt=AdamW
    if [ "$rank" = 1 ]; then opt=Muon; fi
    python benchmarks/packed_training_models.py "$out/full" --optimizer "$opt" \
        --models dense512 dense1024 moe303 e128
    for arm in A B; do
        python benchmarks/packed_training_models.py "$out/full" --optimizer "$opt" \
            --models moe1b --single "$arm"
    done
done
python benchmarks/packed_training_report.py "$out" "$out/report.json.gz"
```

The model runner starts separate processes for different shapes and recipes. The first multi-recipe run encountered an invalidated routing graph capture after a Dynamo reset. The affected run was discarded. A fresh process succeeded. The library-level cause remains open.
