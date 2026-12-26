# NVFP4 on bidirectional encoders

**NVFP4 cleared the 1.25× steady training target against matched MXFP8 in
96 of 96 timing groups on the two HOME RTX 5090s.** The smallest speedup
was 1.2533×. The [active scorecard](bidi_active.csv) covers two dense
encoders and two depths of a 128-expert encoder. E32 whole-model work was
deferred. The results apply to masked byte training with bidirectional
attention. They establish neither an autoregressive recipe nor equal
quality at a fixed token count.

## What changed

- **Dense and routed SiTU-GLU** use NVFP4 for the forward products and
  both backward products of each linear. The experiments cover MS-EDEN,
  Hadamard transforms, 4/6 scale selection, stochastic rounding, saved
  activations and [preparing expert weights during the optimizer update](pair_peak/README.md).
  Matched MXFP8 paths supply the controls.
- **QKV and output projections** can tune operand packing, tiles and
  pipelines independently for each phase. Joint timing applies when
  [forward saves work for backward](projection_direct/transfer/pipeline/commit/README.md).
  The attention core stayed BF16. All tuned runs used 64-wide heads,
  FP32 RoPE tables, RMS prenorm and QK RMSNorm.
- **Routing** runs Sinkhorn per sequence. The tuned eight-block E128
  model divides quota assignment and repair into four pools. This keeps
  expert loads balanced while reducing the work shared across samples.
- **Inference** uses [`rtx.inference()`](../inference.md) for frozen
  weights, shape-specific tuning and replay. [Packed dense inference](masked_dense/inference.csv)
  ran at 1.307–1.825× packed MXFP8 across the AdamW and
  [Muon](masked_dense/muon_prefill/inference.csv) checkpoints at 128–8,192
  tokens. [E128](masked_e128/depth8/inference/README.md) reached
  1.092–1.204× at 512–32,768 tokens.

## Training speed and quality

The [tuned replay](tuned_encoders/README.md) reused three seeds from the
original studies. All 72 groups cleared 1.25× on both wall and GPU clocks.
The numbers below are median speedups over seeds. Compare precisions
within each optimizer column because the optimizers ran on different GPUs.

| Encoder | Tokens per update | AdamW | Muon + AdamW |
|---|---:|---:|---:|
| D512, 18.2M | 8,192 | 1.3595× | 1.2548× |
| D1024, 96.8M | 8,192 | 1.4711× | 1.2799× |
| E128, 331M | 32,768 | 1.3759× | 1.3566× |

At **equal time**, NVFP4 completed more updates on more training bytes
and reduced validation loss and error in all 18 pairs. At **equal data**
after 1,500 updates, loss was higher in 15 of 18 pairs, including all nine
Muon pairs. [Stabilization trials](masked_e32/stabilization/README.md)
found no consistent improvement across optimizers. The measured training
paths remain opt-in.

The timing includes forward, backward, clipping, the optimizer, graph
submission and metric readback. It excludes startup, validation, checkpoint
I/O and deliberate gaps. Even with [compiled kernel reuse](tuned_encoders/deployment/objects/README.md),
including setup over 1,500 updates reduced D512 to 1.181× with AdamW and
1.146× with Muon plus AdamW.

## Isolated kernels and exceptions

The targets were 1.35× in each SiTU phase and 1.35× forward and 1.20×
backward for projections. [Fresh packing](coverage.csv) passed both phases
on 24 of 30 shapes. Optimizer-prepared weights brought three more routed
shapes over the line. The [three accepted exceptions](checklist.md#accepted-performance-exceptions)
are dense D768 H256 at 2K tokens, E32 H128 backward at 4K and a single
D512 output projection forward at 4K. That projection passed all 16
forward groups with eight independent calls.

Run `python -m pytest -q tests/test_tuned_encoders.py tests/test_nvfp4_goal.py`
to check the archived results and score calculation offline. The
[checklist](checklist.md) links individual measurements and the remaining
limitations.
