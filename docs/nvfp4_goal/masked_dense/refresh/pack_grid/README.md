# Packing all three dense SiTU operands in one grid

**D512 AdamW reached 1.30322× full MXFP8 at 8,192 tokens** on HOME GPU 0. All 12 interleaved timing groups exceeded 1.30×, with only 0.00047× margin in the weakest group. Each precision reproduced its own archived loss, accuracy and gradient norm at all 1,500 updates per seed, including all native and common-readout validation checks. This preserves the [fixed-token learning differences](../../../masked_penalty.md).

| Seed | MXFP8 ms | NVFP4 ms | Paired speed | Weakest group | Pooled median ratio |
|---|---:|---:|---:|---:|---:|
| [741](adamw741.json) | 6.457 | 4.960 | 1.30113× | 1.30047× | 1.30174× |
| [742](adamw742.json) | 6.455 | 4.954 | 1.30322× | 1.30308× | 1.30288× |
| [743](adamw743.json) | 6.462 | 4.954 | 1.30421× | 1.30377× | 1.30443× |

The [phase and memory table](updates.csv) reports 16 windows of 93 steps per arm per seed, including clipping, metric readback and AdamW. The forward, backward and optimizer events sample the last step of each window. Allocations are incremental within the paired process. Measurements exclude compilation, validation and four-second gaps. The selected schedule uses one grid for the three NVFP4 packs and the previous separate QKV gradient path. The MXFP8 arm retains its own tuned schedules. Both use BF16 attention, QK RMSNorm and FP32 RoPE. These are the same three archived seeds. The two longer confirmations on 742 and 743 were held out from the scheduling check on 741.

## What the kernel does

The existing peak pass supplies the current four tensor factors and the row equalizers. The [CuTe packer](../../../../../rtx/kernels/eden_projection.py) assigns separate blocks to X, gate/up and down in one grid. It reads gate and up as separate matrices and interleaves them only in the packed operand. Each warp emits 16 adjacent scale bytes in the native MMA layout. The kernel retains both 4/6 fits and the original division by the weight equalizers. Omitting that division failed a gate/up byte comparison despite the equalizers being one. The unaligned input path calls the previous three packers.

The [experimental schedule](../../../../../rtx/experimental_situ_eden.py) defaults to separate packing. For a native gate with joint peaks, linear packing and 1×16 scales, a `joint_pack` value of `x4` starts with X and uses four warps per block. The `w` prefix starts with the weights. The [tuner](../../../../../rtx/autotune/situ_eden.py) offers two, four, eight and sixteen warps for each order in the RHT16 search. The `one_grid` proposal pairs `x4` with the previous `evict64` schedule. Eligible caches use revision 17.

## Full-update ablation

All four seed-741 comparisons used the [dense protocol](../../protocol.md) with 32 updates per window, 524 updates per arm, and the same optimizer and gradient arithmetic. Both NVFP4 arms use [inline rounding](../rounding/README.md). Each NVFP4 challenger matched the separate path at every training reading and all five validation, optimizer and RNG checks. Both Muon arms use batched independent solves. The timings include the entire training update with fresh weights. Setup and validation run outside the timed windows.

| Run | MXFP8 ms | NVFP4 separate ms | NVFP4 x4 ms | x4 vs separate | Wins | x4 vs MXFP8 |
|---|---:|---:|---:|---:|---:|---:|
| [D512 AdamW](packrun0.json) | 6.442 | 4.958 | 4.941 | +0.34% | 4/4 | 1.30456× |
| [D512 AdamW reversed](packrepeat0.json) | 6.462 | 4.956 | 4.953 | +0.04% | 2/4 | 1.30395× |
| [D512 Muon](packrun1.json) | 8.142 | 6.695 | 6.682 | +0.21% | 4/4 | 1.21906× |
| [D1024 Muon](packwide1.json) | 31.933 | 25.229 | 25.207 | +0.09% | 4/4 | 1.26641× |

The four-warp grid won 14 of 16 comparisons against the separate NVFP4 control. Reversing the order weakened its incremental gain. The separate path also cleared 1.30× in seven of eight AdamW groups here. Keep both available. For Muon the NVFP4 step still needs roughly 0.42 ms at D512 and 0.64 ms at D1024 to reach 1.30× at these MXFP8 medians.

## How much search pays

[Isolated measurements](packs.csv) cover five shapes and two RTX 5090s. Each schedule reproduced six packed outputs across three changed inputs. Each timing uses a median of 24 samples of 32 graph replays after warmup in randomized order. D512 H1280 at 8K dropped from 14.34 to 10.24 µs on both boards. Replaying a separate graph inflates the apparent saving relative to packing inside the training graph. The two D512 AdamW comparisons saved about 12–17 µs in the entire six-layer forward.

The [32-trial search](densegridtune1.json) reached x4 on trial 8, selected it and reused the winner with zero additional trials. The winner also used split-four down dW. The [qualification plan](plans.json) retains the archived 64×128 unsplit dW to hold the reduction order fixed. The timings do not establish a benefit from searching all eight variants. A simple separate versus x4 comparison is a reasonable first pair until another geometry wins a repeated full-update test.

## Reproduction

Use the [HOME environment](../../../masked_e128/protocol.md) in the repository root. Use separate idle RTX 5090s for the two optimizers as in the original archive.

```bash
b=$(mktemp -d)
for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$i python -P -m benchmarks.probe_dense_pack "$b/tripack$i.json"
done
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_dense_evict 512 adamw "$b/packrun0.json" --packs x4 w4
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_dense_evict 512 adamw "$b/packrepeat0.json" --packs x4 --reverse
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_dense_evict 512 muon "$b/packrun1.json" --packs x4 w4
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_dense_evict 1024 muon "$b/packwide1.json" --packs x4
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.probe_dense_adjoint 512 "$b/densegridtune1.json" --tune
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.confirm_dense_pack "$b"
python -P -m benchmarks.report_dense_pack "$b" --out "$b"
```
