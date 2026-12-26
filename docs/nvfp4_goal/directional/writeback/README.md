# Can the optimizer publish both NVFP4 expert operands?

Yes for the E128 routed H128 weight math. The [SiTU autograd function](../../../../rtx/experimental_situ_eden.py) consumes supplied packed operands for both forward products, retains the two input-gradient layouts, and computes weight gradients from activations and upstream gradients. Its current parameter interface still expects BF16 leaves for gradient shape, dtype and ownership. The [full decoder benchmark](model/README.md) gives each leaf a two-byte backing scalar and keeps its contiguous BF16 gradient. The optimizer holds the actual master weights.

The [previous AdamW experiment](../../../sparse_writeback.md) on 303M H256 packed only forward with /6. MXFP8 backward still used BF16 model weights. That implementation improved paired desktop throughput by 0.98–1.24% and used about 150 MiB more memory. The current E128 training recipe uses NVFP4 both ways and adaptive 4/6.

## Per-update accounting

Four blocks × 128 experts × 3 matrices × 768 × 128 gives 150,994,944 routed weights. Each FP4 layout uses ½ byte per weight plus one E4M3 byte per 16 weights. This excludes small outer factors, summaries and allocator rounding.

| Storage | Today | Dual writeback |
|---|---:|---:|
| FP32 master | 576 MiB | 576 MiB |
| BF16 model weights | 288 MiB | 0 |
| Forward NVFP4 | 81 MiB transient | 81 MiB persistent |
| Input-gradient NVFP4 | 81 MiB saved until backward | 81 MiB persistent |
| Persistent weights including masters | 864 MiB | 738 MiB |

That saves 126 MiB of persistent weight buffers. Peak allocated memory depends on activation lifetimes and the graph allocator. Gradients and optimizer states are separate. A naive FP32 master leaf receiving a full FP32 gradient could add 288 MiB relative to the existing BF16 gradient and undo the saving. Keep a BF16 gradient buffer or fuse gradient delivery, preserving accumulation and clipping semantics.

Fusing both layouts into the optimizer removes 288 MiB of BF16 stores and 288 MiB of BF16 reads per update. A separate post-update kernel reading FP32 masters adds 576 MiB of reads back. Both variants must still write and consume the packed operands. These are logical byte counts. DRAM savings and complete-step gains require measurement.

## Scale feasibility on trained weights

The current outer factor uses the updated maximum across a bank divided by 1536. No ordinary tile-local epilogue knows that maximum in advance. A fixed weight outer factor of 2⁻¹⁰ lets a tile fit both /6 and /4 candidates without waiting for another CTA. Local block scales still adapt every update. The interval keeping both pre-rounding scales inside normal E4M3 is [6 × 2⁻¹⁰ / 64, 4 × 448 × 2⁻¹⁰], or [0.000091553, 1.75]. Treat all-zero blocks separately.

The [range probe](range.csv) checked all 1×16 blocks in both directions of each routed bank in two [trained prefill checkpoints](../../trained_inference/transfer/prefill/e128/README.md). It verified stored weight hashes. The reconstruction sample uses every 17th block with a layer-specific offset, averaging relative L2 equally by bank, direction and layer. Both fits start from BF16 weights.

| Optimizer | Blocks checked | Minimum nonzero peak | Maximum peak | Outside interval | Dynamic L2 | Fixed L2 |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 18,874,368 | 0.00836 | 0.17773 | 0 | 8.7022% | 8.7035% |
| Muon | 18,874,368 | 0.00595 | 0.15527 | 0 | 8.7010% | 8.7026% |

This establishes endpoint range feasibility only. Fixed scaling changes rounding. The test does not cover early updates, FP32-direct rounding, gradient quality or performance. For a first fused comparison use the same BF16 register rounding and fixed outer factor in both the fused and separate paths. Require matching codes, scales, BF16 gradients and FP32 master and optimizer states across changed graph replays. Record range violations on device and verify before accepting a run. Test direct FP32 to NVFP4 separately. Checkpoint the masters and rebuild derived layouts at initialization and restore. Keep the packed storage valid across accumulation and skipped optimizer steps.

[Probe source](../../../../benchmarks/probe_situ_writeback.py) uses the [checkpoint reproduction procedure](../../trained_inference/transfer/prefill/e128/protocol.md).

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 python -m benchmarks.probe_situ_writeback "$work" range.csv
```

## One-step delay for portable range adaptation

Use the previous committed bank maximum M for both orientations of the newly updated weights. Refit every 1×16 scale on the new values. Keep the decode factor that was actually used alongside the packed operands. Accumulate the new maximum in separate scratch and reduce it for the next successful update. Initialize from the starting weights. Freeze history under evaluation, accumulation and skipped updates. A resume must restore both the published scale and the pending maximum to reproduce the same quantization.

| Outer factor | Largest new block peak for unclamped /4 | Largest for unclamped /6 | Smallest nonzero for both |
|---|---:|---:|---:|
| M / 1536 | 1.167 M | 1.75 M | 0.0000610 M |
| M / 768 | 2.333 M | 3.50 M | 0.0001221 M |

Doubling the delayed factor shifts the normal E4M3 exponent by one. This preserves the effective grid relative to the same delayed peak when both codes are normal and in range. Delaying the peak can still change rounding relative to fresh scaling. In the checkpoint sample the smallest positive block peak was 0.047 times its own current bank peak. The short replay below checks consecutive updates on synthetic inputs. The [three-seed learning study](learning/README.md) tests the following policy for 3,000 matched updates and additional time budgets. An all-zero bank needs an explicit positive seed or retention of the last valid history. Monitor nonfinite and range failures and repack affected banks before use if recovery is required.

The [Muon apply kernel](../../../../rtx/kernels/expert_muon_apply.py) with columns=2 and three stages owns 64×128 values per CTA. Its current publication warp covers eight rows spaced eight apart. It can put the rounded updated weight back into the same 16 KiB of shared memory it just read, synchronize, and let eight warps each pack four 16×16 tiles. The previous GEMM panel allocation is 36 KiB and the two packed payloads with scales take 9 KiB per CTA. The [AdamW writer](../../../../rtx/kernels/expert_adamw.py) currently owns a contiguous 1,024-value strip per CTA. A candidate warp could update two four-value vectors per lane across a 16×16 tile. [CPU geometry tests](../../../../tests/test_situ_writeback_geometry.py) check coordinate coverage and scale limits only. The [implemented exact Muon writer](muon/README.md) fits the storage budget and increased complete routed layer throughput by 6.05–6.13% at 8K.

## What stays in backward

The H128 routed training schedule uses the same [backward implementation](../../../../rtx/experimental_situ_eden.py) with either source of packed weights. The internal `square_weights` flag selects reuse of the weight layouts even when row and column scales are independently fitted. The packed weight input of each activation-gradient product is unrotated. No backward product consumes an optimizer-prepared gradient.

| Product | Gradient operand | Other operand |
|---|---|---|
| Hidden gradient and route dot | MS-EDEN on incoming dY, no rotation | Down weights packed by column using 4/6 |
| Input gradient | MS-EDEN on SiTU gate/up derivatives, no rotation | Gate/up weights packed by column using 4/6 |
| Down weight gradient | Randomized Hadamard over 16 expert slots then MS-EDEN | Saved SiTU activation with route weights, matching rotation and 4/6 |
| Gate/up weight gradient | Randomized Hadamard over 16 expert slots then MS-EDEN | Saved expert input, matching rotation and 4/6 |

[Down preparation](../../../../rtx/experimental_situ_moe.py) and the [gate/up derivative](../../../../rtx/kernels/situ_eden_adjoint.py) still correct the gradient scales and use stochastic scale rounding. A common orthogonal transform R on the shared token axis preserves (RG)ᵀ(RX) = GᵀX before rounding. The training batch supplies both operands of this product. A schedule rotating the reduction axis of dX would also have to rotate the corresponding weight axis and share the sign choices with the gradient producer.

## Measured delayed AdamW writer

Both RTX 5090s picked the 64×64 shared-memory staging path over assembling 16×16 tiles with warp shuffles. The [writer](../../../../benchmarks/situ_adam_pack.py) updates FP32 masters and moments, rounds updated values to BF16 on chip and fits both weight orientations against the last bank maximum divided by 768. It writes no BF16 model matrix. Each of the two autograd leaves uses a scalar expanded to the logical BF16 matrix shape. The gradients still occupy ordinary contiguous BF16 buffers. This benchmark bypasses the public parameter interface.

One E128 routed layer, 8,192 tokens, 256 slots per expert, preassigned routes, GPU time in microseconds. The [protocol](protocol.md) charges both packed operands to the phase generating them and sweeps 256 MiB between updates. Times are medians of 16 observations per arm. Ratios use the median of four group ratios. [Raw GPU 0](pair0.json) · [Raw GPU 1](pair1.json) · [Groups and percentiles](timing.csv)

| GPU | Phase | Current directional | Delayed writer | Speedup |
|---|---|---:|---:|---:|
| 0 | Forward | 166.58 | 92.60 | 1.795× |
| 0 | Backward | 209.93 | 217.43 | 0.965× |
| 0 | AdamW | 726.32 | 784.54 | 0.926× |
| 0 | Total | 1103.16 | 1094.91 | 1.0076× |
| 1 | Forward | 163.20 | 91.86 | 1.776× |
| 1 | Backward | 204.55 | 213.38 | 0.959× |
| 1 | AdamW | 725.11 | 780.63 | 0.929× |
| 1 | Total | 1093.20 | 1085.66 | 1.0066× |

| Control | GPU 0 total speedup | GPU 1 total speedup | Groups faster |
|---|---:|---:|---:|
| Separate AdamW then pack at identical delayed scales | 1.0708× | 1.0716× | 8/8 |
| Current directional with joint input scatter | 1.0076× | 1.0066× | 8/8 |
| Current square with joint input scatter | 0.9992× | 1.0057× | 5/8 |
| All six expert GEMMs in MXFP8 | 1.2473× | 1.2566× | 8/8 |

Against MXFP8 the writer reached 2.089–2.101× forward and 1.990–2.031× backward. Both figures exclude the weight packing paid in the optimizer. Retain the existing dynamic scorecard. The [backward scheduling follow-up](order/README.md) isolated the regression and recovered it. With the same scheduling constraint on both arms the delayed writer improved complete layer throughput by 5.71–5.74%.

[GPU tests](../../../../tests/test_situ_adam_pack.py) at identical current scales reproduced the joint trainer's outputs, all four gradients, gradient norms, RNG state, master weights and moments exactly across three changing updates. Separately, both delayed fused writers matched the delayed standalone sequence exactly, including all payload and scale bytes. The sticky /4 upper-range guard did not trip during timing and did trip on intentionally underscaled inputs. The standalone guard records violations. The [checked trainer](restart/README.md) handles finite upper-range failures and restores the scale history. Small block underflow, empty-bank bootstrap, cross-process resume and accumulation still need qualification. See [learning with delayed scales](learning/README.md), [dual writeback in Muon](muon/README.md) and the [full model replay](model/README.md).

### Reproduction

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_situ_adam_pack.py tests/test_situ_writeback_geometry.py tests/test_situ_directional.py
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.compare_situ_adam_pack "$out/pair0.json" --pressure &
first=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.compare_situ_adam_pack "$out/pair1.json" --pressure --reverse &
second=$!
wait "$first" && wait "$second" || exit 1
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_adam_pack "$out"
```
