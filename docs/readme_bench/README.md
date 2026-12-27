# RTX 5090 layer benchmarks

The main README uses the [updated BalancedMoE measurements](moe_panels.md) for both MoE rows. The original study below remains available for comparison. The current harness tunes the shared expert under CUDA graph replay. Pass `--shared-mode selected_direct` to both tuning and measurement to reproduce the original timing method on current kernels.

[All speedups, latencies and numerical differences](results.md) · [CUDA event samples](measurements.json) · [Selected configurations](tuning.json.gz) · [Benchmark code](../../benchmarks/readme_bench.py)

These measurements answer how much faster a single layer runs on a warm GPU for a given shape. Each comparison uses one RTX 5090 for both arms. The two boards ran independent jobs. The checkout was `8b62454`, with PyTorch 2.15.0+cu132, CuTe DSL 4.9.0 and driver 595.112.07. Shapes are synthetic. Nothing here estimates a full optimizer step or time to a target validation loss.

## Reproduce

From the checkout root, follow the [installation guide](../../README.md#install) and select an idle SM120 GPU. Use a fresh output directory for a cold run. Keep the same device and directory between commands.

```bash
export CUDA_VISIBLE_DEVICES=0
out=$(mktemp -d)
export RTX_AUTOTUNE_CACHE_DIR="$out/cache"
layers="out qkv wide down mlp768 mlp1024 mlp1536 e32 e60 e100"
python -m benchmarks.readme_bench --out "$out" --tune --cases $layers
python -m benchmarks.readme_bench --out "$out" --cases $layers
python -m benchmarks.readme_bench --out "$out" --dynamic --cases out qkv wide down
python -m benchmarks.readme_bench --out "$out" --cases short encoder long images vision128 causal gqa64 gqa128
python -m benchmarks.readme_results --input "$out" --output "$out/report"
```

For a quick check, use only `--cases encoder` in the attention command. Layer workloads need the tuning pass first. The measurement command skips existing result files. The report requires all 28 comparisons and eight dynamic repeats and validates the paired orders, dimensions and estimates. Changing the GPU, clocks, software stack or cache can change the winners.

## Compared operations

Every pair starts with the same BF16 data and upstream gradients. We seed layer initialization with 3901 and inputs with 3125. Both sides return BF16. Linears, MLPs and MoE use static full-graph Torch compilation. PyTorch controls use `max-autotune-no-cudagraphs` so Inductor can compare eligible GEMMs. RTX uses its own layer tuners and normal compilation. We capture CUDA graphs explicitly on both sides. The reproduction harness resets Dynamo between tuning cases and isolates cyclic garbage collection during capture. We added these safeguards after a recompilation limit and an invalidated routing capture, then repeated the interrupted cases. Only complete paired runs enter the tables.

| Layer | BF16 control | RTX workload |
|---|---|---|
| Linear | Bias-free `F.linear` | `MXFP8Linear` or `NVFP4Linear`. Training quantizes activations and weights. Inference uses `to_quantized_weight()` with BF16 activations. |
| MLP | Packed gate/up projection, matched activation, down projection | `MXFP8MLP` uses SwiGLU. `NVFP4MLP` uses SiTU GLU with gate and up bounds of 4 and 25. Each row uses its own matching baseline. |
| MoE | `BalancedMoE(backend="bf16")` with a materialized gather and batched BF16 projections | `BalancedMoE` with MXFP8 or NVFP4 routed experts. Both lower-precision variants use a shared MXFP8 expert. The timer includes routing, gathering, top-4 experts, weighted combine and the shared branch. |
| Attention | PyTorch `varlen_attn` restricted to `SDPBackend.FLASH_ATTENTION` | `mxfp8_flash_attention` for training, `flash_attention(inference_precision="mxfp8")` for inference. Both start from BF16 Q/K/V and include packing. Projections, RoPE and KV-cache decode are outside the comparison. |

The public NVFP4 layers use MXFP8 backward. Their timings do not cover experimental NVFP4 gradient products or optimizer-owned weights. MLPs and MoEs keep dynamic weights even during inference. Only the linear inference case excludes one-time weight packing. Prepacking selects a different kernel path and can cost more than a dynamic forward. For NVFP4 it also changes the default scale from local row regions to a current tensor scale.

The MoE router starts with a random projection of standard deviation 1/√D to avoid ties. The baseline loads the same state. We check token-to-expert assignments and their weights before compilation. Physical slot order can differ. Each input uses a single flat pool and one shared expert. The 32, 60 and 100 expert cases have 512, 2,048 and 1,024 assignments per expert respectively. They cover the three shapes with a complete NVFP4 training schedule search. The BF16 implementation is the repository's compiler-visible reference. Other BF16 libraries may give different ratios.

## Measurement

- `A` is BF16 and `B` is RTX. After five warmups per arm, run `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four seconds between groups. Each arm has 16 observations per phase.
- Record CUDA events around six replays per forward, inference and combined sample. Time one backward replay after a fresh forward outside its interval. Backward includes all requested input and parameter gradients. Measure the complete forward plus backward graph independently.
- For each phase, divide the median RTX time by the median BF16 time within each group. Take the reciprocal of the median of those four ratios. Aggregate shapes with equal weight using a geometric mean. The raw JSON includes each group, the pooled medians and the board snapshots.
- Check finite outputs and gradients against the control, and check split versus combined replays within each arm at relative L2 ≤ 1%. The per-shape differences from BF16 describe quantization on these inputs. See the [training studies](../../README.md#measurements) for model quality.
- Timings exclude compilation, tuning, capture, Python dispatch, optimizer work and host data loading. They use repeated buffers and warm caches. Inference is a separate no-grad graph. Short requests, batch-one generation and cold starts may have very different costs.

## Interpreting MoE results

The E32 NVFP4 backward ratio rounded to 1.00× and its four groups straddled parity. Treat that measurement as a tie. Its complete training pass lost to BF16 in all four groups. E60 and E100 gained more from NVFP4 backward. The tuner retained packed state for E32 and chose recomputation for E60 and E100.

On E100, relative input-gradient differences were 6.70% for MXFP8 and 7.50% for NVFP4. The scalar router logit-scale gradient differed by 307% and 491% respectively. These are single draws with random upstream gradients. The benchmark records relative errors and cannot establish whether the scalar discrepancy changes convergence.

## Tuning scope

We used a fresh persistent cache. The `thorough` layer policy allows 32 trials and a soft 90-second budget **per component**, with CUDA graph measurements for linear forward and backward. Both linear formats share the MXFP8 backward search for each shape. We allowed saved MoE states with up to 256 MiB of additional storage. MXFP8 searches the routed expert implementation. NVFP4 uses fixed grouped forward projections and explicitly compares the current, packed and recomputed training plans. Router and shared MLP tuning are separate. The NVFP4 and MXFP8 results cover the public layer configurations only.

For attention, we gave the tuner the actual host sequence lengths for every batch. The `extensive` policy allows 64 trials and a soft 180-second budget. Training selects a schedule using forward plus backward. Inference compares CuTe and eligible Triton schedules independently. See [tuning coverage](results.md#tuning-coverage) for the actual counts. The [configuration export](tuning.json.gz) includes trial statuses and reported compilation time where the runtime logs provide them. Compilation times do not include the entire warmup.

## Why can dynamic inference win?

A separate CUDA profiler pass on QKV (8,192 × 1,024 → 3,072) found that the dynamic path selected a ping-pong GEMM. The packed-weight path selected a different GEMM. The difference in GEMM time outweighed the change in packing cost on this shape.

| Format and mode | Scaling and quantization | GEMM |
|---|---:|---:|
| MXFP8 dynamic | 9.8 µs | 78.6 µs |
| MXFP8 packed | 7.1 µs | 119.9 µs |
| NVFP4 dynamic | 10.9 µs | 42.2 µs |
| NVFP4 packed | 13.3 µs | 92.0 µs |

These are mean device times over eight profiled graph replays. The headline speedups use unprofiled timings. Repeat the diagnostic after tuning with `python -m benchmarks.readme_bench --out "$out" --profile-linear --cases qkv`.
