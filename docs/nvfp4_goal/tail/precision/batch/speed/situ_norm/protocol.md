# SiTU prenorm comparison

Run from the repository root with the same local byte corpus, Torch 2.15 environment and device mapping as [the dense training comparison](../protocol.md). The trials reuse each board's frozen schedule winners. Select the board from the final digit of the filename. GPU 0 uses seed 713 and GPU 1 uses 714. The two seeds also reverse arm order. Hardware and seed effects cannot be separated.

## Fused implementation

[SiTU prenorm](../../../../../../../benchmarks/tail_situ_norm.py) keeps the forward and backward GEMMs, loss, SiTU activation and per-head Muon policy fixed.

- **NVFP4** computes FP32 inverse RMS and the maximum absolute normalized BF16 value in the same warp. It scans the two weights in contiguous chunks and keeps the original reduction over current input and weight peaks. The second kernel recreates normalized values from the residual in registers, including the BF16 rounding boundary, before equalization and 4/6 selection. This removes the normalized BF16 write and one read. The scale depends on the complete tensor, so packing still follows the reduction. Backward already uses the saved NVFP4 input, with RHT16 and stochastic gradient rounding. It never needed normalized BF16 for dW.
- **MXFP8** emits channel-axis E4M3 values and row-major E8M0 codes from RMSNorm for the gate/up GEMM. It regenerates normalized BF16 values from the residual, inverse RMS and gain inside the weight-gradient pack. This produces independent token-axis scales and packs the gate/up weight transpose in the same grid. Down and the SiTU derivative retain the existing recipes. The two BF16 preactivations and packed gated product remain saved.
- **Both** compute RMSNorm gradients from the residual, affine weight, FP32 inverse RMS and gradient of the normalized value. They also use [the no-copy QKV experiment](../prenorm/README.md) for model timing. QK normalization, FP32 RoPE, causal BF16 attention, optimizer-visible matrices and the input stream are unchanged.

## Timing and replay

The stage trials use fixed 8K × D512 × H1280 and 32K × D1024 × H2560 shapes. Each stage measurement averages 16 CUDA Graph forward/backward replays. The common four groups use ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Speed is the median of the four ratios of group medians. Independent phase medians can differ from the joint interval. Each row records the worst group as well. Direct MXFP8/NVFP4 trials enforce identical inputs, gains, weights and upstream gradients. Comparisons against the previous producer use separate pairs for each precision.

All stage arms use fullgraph compilation and AOTAutograd. Two changed-input replays must match the unfused control with identical RMSNorm reduction order for every output, gradient and RNG state. The previous Inductor expression uses a different reduction tree. Compare its outputs and gradients separately. Saved tensor hooks record shape, dtype and whether storage starts at an input pointer. The model trials compile the decoder, loss and accuracy, then capture clipping, optimizer and refresh in the full update graph. All four short model runs take 5 setup and 48 timed steps per precision. The sustained comparison takes 5 setup and 512 timed updates per precision and ends with eight disjoint validation batches. These use constant LR and provide a short-horizon check only.

## Reproduction

For the primary cases use `d512-m8-1` on GPU 1 or `d1024-m32-0` on GPU 0. Use an empty output directory. The stage and model drivers reject changed device identities and occupied destinations.

```bash
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
export CUDA_VISIBLE_DEVICES=1
speed=docs/nvfp4_goal/tail/precision/batch/speed
name=d512-m8-1.json
out=results/situ_norm
python -m pytest -q tests/test_tail_situ_norm.py tests/test_tail_prenorm.py tests/test_tail_fast.py tests/test_tail_fast_rope.py
python -m benchmarks.profile_tail_situ_norm "$speed/$name" "$out/stage/$name"
python -m benchmarks.compare_tail_situ_norm "$speed/$name" "$out/pair/$name"
python -m benchmarks.profile_tail_situ_norm --model "$speed/$name" "$out/model/$name"
```

For the switched-board check use `d512-m8-0.json` or `d1024-m32-1.json` with the appropriate board. These cases lack a prior QKV-only model run. Reuse the original frozen layer control directly. The fullgraph driver verifies the token digest, initial weights and random stream.

```bash
mkdir -p "$out/model"
python - "$speed/$name" "$out/model/$name" <<'PY'
import json
import sys
from pathlib import Path
from unittest.mock import patch
import torch
from benchmarks import profile_tail_situ_norm as p

reference, dest = map(Path, sys.argv[1:])
p.perf.batch.study.tail_grid.setup()
with torch.cuda.stream(torch.cuda.Stream()), p.perf.batch.mixed.experiment(), patch.object(p.perf.layers, "CommonBlock", p.Block):
    p.full.run(reference, dest)
data = json.loads(dest.read_text())
data["situ_source"] = p.source()
data["setup"].update(qkv="recompute_in_dw_pack", situ="prenorm")
dest.write_text(json.dumps(data, indent=1, allow_nan=False))
PY
```

Run the sustained trials using `d1024-a16-0.json` on GPU 0 and `d1024-m32-1.json` on GPU 1. The Muon case also checks the held-out digest and random stream against the prior sustained run.

```bash
python -m benchmarks.sustain_tail_situ_norm "$speed/$name" "$out/sustained/$name"
```

To audit the deposited raw records and regenerate their CSVs, run `CUDA_VISIBLE_DEVICES="" python -m benchmarks.report_tail_situ_norm`.
