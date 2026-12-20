# Hybrid outer scales in 303M sparse training

20 December 2026 · [Frozen expert screen](sparse_outer_scale.md) · [Full-step samples and training logs](sparse_outer_training.json.gz)

The sparse trainer accepts `--outer-scales hybrid` with NVFP4 experts
and either `--execution compact` or `--execution wide`. The default remains
`current`. The policy is specific to the fixed encoder study. It assumes
that an affine RMSNorm without bias directly feeds each routed gate.

- **Gate input.** Use a power-of-two decode factor that covers
  `max(84, 1.01 * sqrt(D) * max(abs(gamma)))` with E2M1 × E4M3.
  The minimum factor is 1/32. The 1% allowance covers ordinary FP32
  reduction and BF16 rounding error. The upper bound alone gives no
  guarantee for blocks smaller than the E4M3 scale floor.
- **Expert weights.** Preserve the original power-of-two scale for
  each grouped weight tensor. Reduce the writeback peaks across all
  layers in one batched update, using the freshly rounded BF16 weights.
  This avoids hard-coding a maximum weight magnitude.
- **SwiGLU or SiTU product.** Compute its current factor on each forward.
  Both projections retain AMAX block scaling, BF16 saved state and
  MXFP8 backward.

The optimizer graph updates one preallocated FP32 triplet per layer.
Counters record unsafe upper bounds or nonfinite maxima and are checked at
validation. A separate probe on the first validation pool reports actual
normalized blocks above the ceiling and the fraction below the floor.
Only that probe samples actual blocks. Registered buffers are nonpersistent.
The evaluator rebuilds them after loading weights and moving the model
to CUDA. Refresh them after any out-of-band parameter changes.

## Measurement protocol

The RTX 5090 comparison uses seed 841, the trained 12,000-step SwiGLU
checkpoint, MXFP8 attention and compact expert moments. The two graphs
include forward, backward, clipping, optimizer update, scale preparation
and parameter writeback. The timed region replays a resident batch
with zero learning rate. Data preparation and evaluation are excluded.
Each comparison includes four groups in ABBABAAB / BAABABBA / BAABABBA /
ABBABAAB order with four-second gaps and 10 updates per sample. The second
comparison swaps the policies assigned to A and B. Each graph was also
checked on eight different masked training windows before timing.

| Comparison | Policy | Median ms | p95 ms | p99 ms |
|---|---|---:|---:|---:|
| First | Current | 21.871 | 22.406 | 22.410 |
| First | Hybrid | 21.789 | 22.330 | 22.344 |
| Reversed | Current | 21.891 | 22.426 | 22.426 |
| Reversed | Hybrid | 21.827 | 22.363 | 22.363 |

Each row has 16 samples of mean step time. The median paired speedups
were 1.0037× and 1.0029×. All eight group ratios favored hybrid, with
both comparisons inside the 2% timing tolerance. Losses matched on all
eight windows in both comparisons. The reverse run measured median
relative gradient L2 of 0.720% between policies, 0.704% between repeated
current passes and 0.692% between repeated hybrid passes.

## Learning check

Two fresh 256-update runs used the same starting parameters, FineWeb
windows, masks, optimizer, schedule and 36,790 validation targets. Each
consumed 1,966,080 bytes with ordinary learning rates. The policy was the
only recipe change. At initialization both scored 8.1333 bits. No
range violation was recorded and all sampled normalized blocks were
above the floor. One seed at this horizon cannot establish convergence
equivalence.

| Policy | Step 128 bits | Step 256 bits | Step 256 accuracy |
|---|---:|---:|---:|
| Current | 2.9607 | 2.4158 | 52.12% |
| Hybrid | 2.9708 | 2.4292 | 52.05% |

After checkpoint reload, the same 420 held-out documents supplied
32,351 masked targets. The BF16 check changes only the expert projections
and retains the MXFP8 attention configuration.

| Training policy | Native bits | Native accuracy | BF16 expert bits |
|---|---:|---:|---:|
| Current | 2.17526 | 55.89% | 2.17457 |
| Hybrid | 2.18295 | 55.78% | 2.18310 |

Keep the feature opt-in. The measured step savings are small, and
the single training pair slightly favors current scaling on both splits.

## Reproduction

```bash
export CUTE_DSL_USE_EXTENSION_COMPILER=1 TORCHINDUCTOR_COMPILE_THREADS=1
python -m benchmarks.sparse_speed --checkpoint "$CHECKPOINT" \
  --arms compact compact --attention mxfp8 --outer-scales current hybrid \
  --repeats 10 --output pair.json
python -m benchmarks.sparse_speed --checkpoint "$CHECKPOINT" \
  --arms compact compact --attention mxfp8 --outer-scales hybrid current \
  --repeats 10 --check-replays --output reverse.json
for policy in current hybrid
do
  python -m benchmarks.train_sparse_mlm "$policy" swiglu \
    --attention mxfp8 --execution compact --outer-scales "$policy" \
    --steps 256 --seed 841 --eval-every 128 --val-batches 32 \
    --save-every 256 --log-every 16
  python -m benchmarks.eval_sparse_mlm "$policy" --arm swiglu
done
```

Use the study's full FineWeb corpus and set `CHECKPOINT` to the original
seed 841 step-12000 SwiGLU `latest.pt`. The archive contains metrics,
fingerprints and timing samples. No parameters or corpus examples are included.
