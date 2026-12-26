# Tuned D512 training, restart and inference

The reusable `EdenProjection` and `EdenSiTU` modules reproduced the [fixed schedules](../refresh/overlap/README.md) on seed 741. Each precision matched its own archived training history and every saved validation reading exactly. All eight timed groups exceeded 1.25× on both GPU and wall clocks. This is one integration check on each optimizer. Keep the multi-seed scorecard separate.

| Optimizer | MXFP8 ktoken/s | NVFP4 ktoken/s | GPU median | GPU minimum | Wall median | MXFP8 loss / accuracy | NVFP4 loss / accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| [AdamW](adamw.json) | 1,269 | 1,727 | 1.36086× | 1.36048× | 1.36076× | 0.54998 / 83.70% | 0.56922 / 83.01% |
| [Muon + AdamW](muon.json) | 1,008 | 1,262 | 1.25391× | 1.25183× | 1.25379× | 0.50421 / 85.07% | 0.52623 / 84.14% |

Throughput uses the median wall time of 16 blocks per arm. Speedups use the median of four within-group ratios. Each group has four blocks of 93 updates per precision, balanced in opposite orders with four seconds between groups. Setup, tuning, validation and saving are outside the timed updates. Both arms trained for 1,500 updates including 12 startup steps. Validation covers 19,712 masked targets. At equal tokens the NVFP4 loss gap remains +0.01924 for AdamW and +0.02203 for Muon. The smallest wall ratio was 1.25162×, leaving little margin.

## Scope

- Two HOME RTX 5090s, one optimizer per GPU, Torch 2.15.0+cu132. Six bidirectional blocks, 18,227,456 parameters, width 512, SiTU hidden 1,280, eight 64-wide heads, 16 × 512 masked bytes. Both arms use BF16 attention, RMS prenorm, QK RMSNorm, FP32 RoPE tables and tied embeddings.
- The MXFP8 control uses the archived tuned QKV, output and SiTU schedules. The NVFP4 arm tunes all three roles for training on each GPU with 32 trials per role. Projections retain BF16 references with direct gradients and pipeline search. SiTU uses RHT16. Both searches kept parallel SiTU backward. Projection trials include a repeated forward winner at the start of gradient tuning.
- A first attempt stopped at the common MXFP8 readout because the reusable SiTU module exposes different parameter names. The recorded comparison reused the completed search caches. The harness maps only the two SiTU names at readout, verifies parameter identity and order, and checks per-head Muon and separate gate/up matrices. The NVFP4 module checkpoint uses its own keys. Loading an old benchmark checkpoint directly into the new modules remains untested.
- Each fresh process reconstructed the training graph, reloaded 18 schedules with zero new trials, and restored model, optimizer, step and CUDA RNG in place. State digests cover 251 tensors for AdamW and 203 for Muon. Update 1,500 validation and all eight continuation readings matched. The continuation reused the first eight training batches. RNG and state digests matched at updates 1,500 and 1,508.
- At step 1,500, `rtx.inference(model)` prepacked all 18 modules. Their stored weights and scales occupied 10,174,512 bytes versus 36,175,872 bytes for BF16 weights. This measures just these tensors. Two different held-out inputs produced exactly equal live and packed logits within eager and within compiled execution, including graph replay. A second snapshot reused all 16 inference observations without adding any. These checks do not measure inference speed.

## Reproduce

Use the repository root and the same HOME GPU assignments. The harness checks the archived GPU UUID, Torch version and data. Use a new output directory for each comparison. The training case requires the local TinyStories byte array at `training_data/tinystories-train-00000.byte_tokens.npy` and CUDA 13.2 development tools.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=3
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
work=$(mktemp -d)
for opt in adamw muon
do
    export CUDA_VISIBLE_DEVICES=0
    if [ "$opt" = muon ]; then export CUDA_VISIBLE_DEVICES=1; fi
    python -P -m benchmarks.check_dense_eden_stack "$opt" "$work/$opt" || exit 1
    python -P -m benchmarks.restart_dense_eden_stack "$opt" "$work/$opt" || exit 1
done
python -P -m benchmarks.report_dense_eden_stack --out "$work/report" "$work/adamw" "$work/muon"
```

Audit the archived runs without GPUs using `python -m benchmarks.report_dense_eden_stack` and `python -m pytest -q tests/test_dense_eden_stack.py`. The report requires exact archived histories, successful trial records and all group ratios at or above 1.25×.
