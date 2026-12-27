# Full and two-block Muon for routed experts

[Matched learning curves](learning.svg) · [Late training by time](time.svg) · [All evaluations](validation.csv) · [Timing and quality](summary.csv) · [Per-update evidence](evidence.json.gz)

## Experiment

The [packed 1B encoder](../profile_2048/optimized/README.md) uses 100 routed SiTU experts per layer, 12 layers, top 4, 1,024 model channels and 256 hidden channels per expert. Each update processes 100 complete sequences of 512 bytes, exactly 2,048 rows per expert. NVFP4 projections and expert GEMMs, producer RMSNorm, MXFP8 attention, routing and model shapes are identical.

The control updates each expert's gate, up and down separately. The treatment splits each gate and up along rows, and down along columns. This changes 3,600 independent matrices to 7,200. Each half does its own normalization and five Newton–Schulz iterations. Both arms use FP32 masters and momentum, Nesterov with 0.95 momentum, LR 0.0003, weight decay 0.01 and global clipping at 1. The AdamW-matched Muon multiplier stays at 0.2 × √1024 for both geometries. Shared experts, attention including per-head QKV and parameters using AdamW keep their original updates.

The [experimental hook](../../../benchmarks/packed_split_muon.py) changes only the delayed routed publication group, including the first eager step. Gate/up uses contiguous views. Down writes BF16 lookahead directly into block order, then reads and writes the physical FP32 master in the final GEMM. The codec keeps its original forward and transposed layouts. Each training run reuses the same model tuning decisions. The block variant changes the Gram and polynomial dimensions to 128 within the existing optimizer schedule. There was no separate hyperparameter or kernel search for the treatment.

- **Fresh** starts from the same initial weights, initial RNG seed 933 for training, raw examples, masks and targets. It trains from 0 to 2,499 updates.
- **Continuation** restores the same archived full-Muon checkpoint at 2,499, including optimizer state, delayed peaks and RNG. Each arm consumes the next segment through step 4,998. The split continuation therefore tests switching mid-training. It does not extend the fresh split run.
- Each arm sees 127,948,800 tokens and 19,242,300 supervised targets. Validation uses the same 30,800 held-out targets every 75 updates and at the endpoint. Repeated checks share a validation set and trajectory. Only one seed was tested.

## Results

Splitting improved the board-adjusted throughput estimate by **4.03%**. It won 24 of 34 loss checks when training from initialization. After switching from full Muon at step 2,499, it lost 30 of 34. The fresh two-block run needs a second segment on its own trajectory before we can judge longer training. Keep full Muon as the default.

| Starting point | Policy | Final loss | Final accuracy | Last 5 mean loss | Last 5 mean accuracy | Clipped steps |
|---|---|---:|---:|---:|---:|---:|
| Fresh | Full | 0.107589 | 96.675% | 0.110335 | 96.625% | 397 |
| Fresh | Split | 0.105953 | 96.795% | 0.108632 | 96.711% | 351 |
| Step 2,499 | Full | 0.078844 | 97.614% | 0.080048 | 97.579% | 1 |
| Step 2,499 | Split | 0.083129 | 97.493% | 0.082000 | 97.527% | 1 |

![Validation loss and accuracy by matched updates](learning.svg)

| Starting point | Policy | GPU | F+B ms | Optimizer ms | Update ms | k tokens/s |
|---|---|---:|---:|---:|---:|---:|
| Fresh | Full | 1 | 152.92 | 40.30 | 193.26 | 264.93 |
| Fresh | Split | 0 | 158.79 | 34.68 | 193.52 | 264.57 |
| Step 2,499 | Full | 0 | 158.33 | 42.60 | 200.98 | 254.75 |
| Step 2,499 | Split | 1 | 151.68 | 33.74 | 185.46 | 276.06 |

The two 5090s swap roles between pairs. The geometric mean of the two within-pair split/full throughput ratios is 1.0403×. This controls for a stable multiplicative board effect, subject to clock variation and differences between phases. Optimizer speedup is 1.211×. The corresponding forward/backward ratio is 1.003×. Each row covers 2,489 timed updates after ten warmups. CUDA events time the phases. Wall timing includes input staging and synchronous metric readback, excluding validation, graph capture, setup and final checkpoint writing.

A separate same-GPU check uses the [earlier optimized full-Muon replay](../profile_2048/optimized/README.md) on GPU 1 and the matching first 440 timed updates of the split continuation. Optimizer time falls from 40.32 to 33.51 ms, wall time from 192.23 to 184.98 ms, giving a 3.92% throughput gain.

The first fresh validation under 0.12 loss was at 2,025 split updates (395 s of training) versus 2,100 full updates (406 s). Both reached 96.5% accuracy at 2,100. In the continuation both first passed 97.5% at 2,175 additional updates. Full reached loss 0.09 earlier (1,350 vs 1,650), and split reached 0.085 earlier (1,725 vs 1,875). These first crossings include update one and exclude evaluation, capture and saves. They depend on validation cadence and board assignment.

![Late training by measured seconds](time.svg)

All four checkpoints were checked for finite state and the expected update count. Masters, momentum and Adam moments were FP32. No delayed-scale repairs were recorded. Within each pair the schedules, data and initialization hashes, first assignment digest, repair counts and first-step predictions matched.

## Memory

The fresh runs measured PyTorch allocator segments before the first optimizer step and after optimizer capture. GPU capacity reported by CUDA was 31.36 GiB. The snapshots measure memory between replays.

| After capture, GiB | Full | Split |
|---|---:|---:|
| Ordinary pool, total | 9.803 | 9.803 |
| Ordinary pool, allocated | 9.506 | 9.506 |
| Graph pools, total | 20.182 | 20.162 |
| Graph pools, allocated between replays | 1.872 | 1.872 |
| All pools, total | 29.984 | 29.965 |
| Free on device | 0.582 | 0.598 |

The allocator's live total of 11.38 GiB excludes transient graph addresses reused on replay. Setup already reached 21.56 GiB allocated before the first optimizer step. Forward/backward and validation capture held 19.83 GiB of graph pools before optimizer capture. The optimizer added only 0.35 GiB for full Muon and 0.33 GiB for split. Ordinary pool slack was under 0.30 GiB. Graph-pool slack includes storage needed during execution. These snapshots cannot tell how much can safely be shared.

The next measurement should map peak liveness inside the training graph and separate saved tensors from temporary workspaces. First check whether disjoint training and evaluation temporaries can share storage while protecting persistent gradients, graph outputs and overlapping stream lifetimes. No allocator or pool sharing change was made in these runs.

## Direction diagnostic

For each of the 3,600 routed matrices at the original step-2,499 checkpoint, we ran the [five-step reference](../../../rtx/optim/__init__.py) on the saved FP32 EMA. This isolates the orthogonalizer. The actual Nesterov direction also uses the next clipped gradient. The diagnostic matches the two outputs' RMS per matrix for the last two columns only. Training uses the ordinary shape multiplier.

| Matrix | Raw RMS ratio | Cosine | Spectral norm ratio | Inner product with EMA ratio |
|---|---:|---:|---:|---:|
| Gate | 1.005 | 0.855 | 1.269 | 1.152 |
| Up | 0.991 | 0.851 | 1.284 | 1.169 |
| Down | 1.013 | 0.868 | 1.268 | 1.145 |

[Per-matrix diagnostics](expert_momentum.csv.gz) show comparable average RMS and a larger leading singular value. Independent blocks can reinforce the same directions. This observation alone cannot attribute a validation difference to that mechanism.

## Reproduction

Use the same local assets and environment as the [original replay](../profile_2048/README.md#replay). Set FIRST_WORK and NEXT_WORK to the two input directories. PREVIOUS is the original 2048 directory with its step-2,499 checkpoint, CONTINUATION has the matched second-segment plans. NV_CACHE is the warmed optimized cache. ROOT must be a fresh directory. The following serial example uses the board assignment of the study. In the measured runs each board started its second job after the first one finished.

```bash
set -e
export RTX_ROUTING_HARD_CACHE_ENTRIES=32 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_ALLOC_CONF=expandable_segments:True
run_expert_study() {
    local name=$1 gpu=$2 work=$3
    shift 3
    mkdir -p "$ROOT/$name"
    cp -a "$NV_CACHE" "$ROOT/$name/nv-cache"
    CUDA_VISIBLE_DEVICES="$gpu" python -m benchmarks.profile_packed_batch \
        --work "$work" --previous "$PREVIOUS" --continuation "$CONTINUATION" \
        --out "$ROOT/$name" --joint --panels auto --backward 40 --inverse 2 \
        --steps 2499 --train-eval "$@"
}
run_expert_study muonfull 0 "$NEXT_WORK"
run_expert_study muonsplit 1 "$NEXT_WORK" --split-experts --signature "$ROOT/muonfull/signature.json"
run_expert_study freshsplit 0 "$FIRST_WORK" --fresh --split-experts
run_expert_study freshfull 1 "$FIRST_WORK" --fresh --signature "$ROOT/freshsplit/signature.json"
python -m benchmarks.report_packed_split_muon "$ROOT" "$REPORT" --checkpoint "$PREVIOUS/checkpoint.pt"
```

Each final checkpoint uses standard master and momentum shapes. Retain its experiment.json alongside it. A split run requires re-enabling the experimental policy after restoration. The [test](../../../tests/test_packed_split_muon.py) checks the FP32 momentum, update relative error below 0.002, peak reduction and byte equality of both pack orientations against independent re-encoding on fresh gradients and graph replay.
