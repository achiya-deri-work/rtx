# Selective MXFP8 forward with NVFP4 training

Follow the [per-head Muon comparison](../head_muon/protocol.md), including the 16-block, D512 TinyStories decoder and four paired seeds 713–716. Each run uses 3,000 updates of 8 × 512 tokens and a fixed held-out sample of 65,536 targets every 100 steps. The attention core is BF16 causal SDPA. Keep RMS prenorm, per-head QK normalization, FP32 RoPE and the original residual initialization. Use the archived per-head controls. All interventions use identical initialization, optimizer, token order, held-out data, board per seed and NVFP4 rounding stream. Full MXFP8 consumes its own random stream.

| Code | Gate and up forward | V and O forward | Q, K and down forward | All hidden linear backward GEMMs |
|---|---|---|---|---|
| mx | MXFP8 | MXFP8 | MXFP8 | MXFP8 |
| pre | NVFP4 | NVFP4 | NVFP4 | NVFP4 |
| gate | MXFP8 | NVFP4 | NVFP4 | NVFP4 |
| vo | NVFP4 | MXFP8 | NVFP4 | NVFP4 |
| both | MXFP8 | MXFP8 | NVFP4 | NVFP4 |

## Which computations change?

The [research gate](../../../../../benchmarks/tail_mx_gate.py) packs X and the gate/up weights into E4M3 with E8M0 scales per 32 values. It uses one MXFP8 GEMM with interleaved gate/up rows, FP32 accumulation, FP32 SiTU, a saved BF16 pair per channel and a 4/6 NVFP4 gated product. The 128 × 128 ping-pong kernel exchanges 64 × 32 FP32 tiles in four rounds per warp group to fit two TMA stages on SM120. The original 128 × 32 exchange required 101,392 bytes and exceeded the shared-memory budget by 16 bytes.

The NVFP4 down GEMM reads the new gated product. The original NVFP4 adjoint reads the same product for down dW and the paired preactivations for the derivative that feeds gate/up dW and dX. The algorithm still prepares separate NVFP4 X and gate/up weights for backward. This is one gate/up GEMM with two sets of packed inputs. There is no BF16 correction product. The original 16-wide rotation, stochastic scale rounding and weight-gradient arithmetic remain active.

The [V/O intervention](../../../../../benchmarks/tail_mixed_study.py) splits only forward QKV. A 1,024-row NVFP4 projection produces Q and K, and a 512-row MXFP8 projection produces V. O uses MXFP8. The original fused 1,536-row NVFP4 backward computes the QKV gradients. The test checks bitwise Q/K equality, matching V/O against independent MXFP8 calls and matching dX, dW and RNG against NVFP4 given fixed upstream gradients. End-to-end upstream gradients can change. The isolated gate test substitutes the new preactivations and gated product independently into the original NVFP4 layer and checks all gradient dependencies. The fullgraph check uses compiled peak division in its eager oracle.

The implementations are scoped to a dedicated worker process and this study shape. No public schedules or precision defaults change.

## Scoring

Use the same five-score late window from 2,600 through 3,000. Compute paired differences across four seeds with exploratory two-sided Student intervals. The interaction is both minus gate minus vo plus pre. A negative interaction for loss indicates a larger gain from combining the two than the sum of their separate gains. The original [endpoint margins](../margins.json) still apply to the single step-3,000 loss and accuracy using paired one-sided bounds. Report the native metric and the common BF16 readout separately.

Time fresh CUDA Graph updates 401–496 with forward, backward, loss, gradients, clipping, Muon, AdamW and weight refresh. Each of 16 samples per arm averages six updates. Use ABBABAAB, BAABABBA, BAABABBA, ABBABAAB with four-second gaps and reverse labels on GPU 1. Use the reciprocal of the median within-group candidate/control latency ratio. The control is per-head full MXFP8 in each pair. The independent phase capture verifies 18 updates against the uninstrumented trajectory including the RNG, optimizer and parameters. Keep the last 16 timings. Compare validation at 400 and 500 and aggregate training metrics against each archived run. Exclude the raw convergence throughput because focused tests can share those boards.

Apply each board's speed ratio to both assigned seeds for estimated equal-time quality. Stop when the faster arm reaches 3,000 steps, interpolating the other arm between adjacent five-score windows. Repeat for 11 stopping points from 2,000 to 3,000 to expose endpoint sensitivity. Compare first completed five-score windows crossing each prior fixed target. These estimates exclude warmup overhead, validation, data staging, compilation and tuning.

## Reproduction

Use the [HOME environment](../protocol.md). Each timing directory must be fresh. The training worker checks matching cached records and skips them. Pass --helper to the profiler to locate the GPU benchmarking skill's paired_bench.py if needed.

```bash
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -q tests/test_tail_mx_gate.py
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.tail_mixed_study gate vo both --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.tail_mixed_study gate vo both --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.tail_mixed_study gate vo both
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.profile_tail_mixed 713 pre gate vo both &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.profile_tail_mixed 714 gate pre both vo &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.report_tail_mixed
```

Generate the [interactive comparison](index.html) after the final report with `python -m benchmarks.view_tail_mixed`. The [fixed-weight study](readout/README.md) uses archived NVFP4 training snapshots separately.
