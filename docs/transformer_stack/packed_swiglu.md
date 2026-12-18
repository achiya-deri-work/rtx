# Compiled SwiGLU training on packed images

19 December 2026 · HOME RTX 5090 · Torch 2.14.1+cu132 · [Raw pairs, plans and tuning trials](packed_swiglu.json.gz)

RTX MXFP8 beat max-autotuned BF16 SwiGLU in forward plus backward on both
cards. In the six-block classifier the mixed pack gained about 5% throughput.
The resized pack gained about 2%, close to the screening threshold.

| Tokens | GPU | BF16 layer ms | RTX layer ms | Layer speedup | BF16 step ms | RTX step ms | Step speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 14,176 | 0 | 0.721 | 0.647 | 1.114× | 11.035 | 10.821 | 1.021× |
| 14,176 | 1 | 0.694 | 0.622 | 1.116× | 10.627 | 10.427 | 1.021× |
| 16,384 | 0 | 0.852 | 0.702 | 1.214× | 13.885 | 13.213 | 1.049× |
| 16,384 | 1 | 0.818 | 0.667 | 1.225× | 13.307 | 12.617 | 1.052× |

Each pair uses 16 samples per arm, five warmups per arm and CUDA events.
The orders are `ABBABAAB`, `BAABABBA`, `BAABABBA`, `ABBABAAB` with four
seconds between groups. Times are pooled medians. Speedup is the reciprocal
of the median of the four within-group RTX/BF16 median ratios. Every
group favored RTX. Individual times varied by more than 2% in some runs.
For resized steps the paired latency reductions were 2.04% and 2.02%.
Two of the eight groups on that pack gained less than 2%. Treat that
small step advantage cautiously.

## What changed

The [earlier schedules](packed_mlp_diagnosis.md) materialized the whole
BF16 gate/up derivative, then read it again for two different quantizations.
The fused kernel recomputes the same FP32 projections and rounds the
derivatives to BF16 in shared memory. It packs them along features for dX
and independently along tokens for dW. This avoids a 64 MiB BF16 temporary
at 16,384 tokens. The two packed buffers have separate lifetimes from the
saved product. Independent GEMMs overlap and use FP32 reductions.

Native dW scales are stored in the layout used by TMA. At 14,176 tokens
only the final 32 positions of the 14,208-wide workspace need zeros.
The derivative and down-weight preparation kernels write that padding.
The forward pack and the public input and output shapes stay unchanged.

The first version with a 64 × 128 forward tile measured 1.067× and
1.167× in the layer at 14,176 and 16,384 respectively. With the narrower
64 × 64 tile, the paired results above cleared 1.1× on both cards. Each
shape had 12 RTX tuning trials and six confirmation rounds. Both searches
chose the four-way split proposal. We swapped cards and repeated the
comparisons using the same plans. This is a measured candidate in the
[saved MXFP8 search](../mxfp8_mlp.md), with fixed defaults unchanged.

## Controls and precision

* The [trained RMSNorm ViT](packed_imagenette_rms.md) supplies the FA4-arm
  seed 913 checkpoint. Each layer pair uses identical third-block inputs,
  upstream gradients and weights, width 512, gated width 1,024 and no bias.
  BF16 uses two ordinary linear calls with SiLU and multiplication.
* Both classifier arms use **RTX MXFP8 attention**, identical 16-image
  packs, RMSNorm, 2D RoPE, optimizer state and FP32 masters. Only the MLP
  changes. Each timed sample includes GPU augmentation, staging, forward,
  loss, backward, clipping, AdamW and weight refresh. Restore, compilation
  and JPEG decode are outside the timer. Both arms use static fullgraph
  Inductor with max autotuning and an outer CUDA graph.
* The new layer matched the original RTX output, input gradient and both
  weight gradients bit for bit on these samples. Each compiled layer was
  replayed 12 times with exact checks. Against BF16, relative L2 errors
  on the two image packs were 1.56–1.60% for output, 2.23–2.31% for dX,
  2.06–2.07% for gate/up dW and 1.60–1.77% for down dW.
* Classifier logits differed by 0.55–0.58% relative L2 between precision
  modes. Within each arm the compiled-to-eager gradient cosine exceeded
  0.99998. Restored replays matched logits and loss exactly. Global
  gradient norms varied by under 0.01% within an arm. These checks cover
  checkpoint updates. They do not measure convergence.

## Memory

| Tokens | BF16 live MiB | RTX live MiB | BF16 build peak MiB | RTX build peak MiB |
|---:|---:|---:|---:|---:|
| 14,176 | 549 | 604 | 1,664 | 1,308 |
| 16,384 | 551 | 620 | 1,829 | 1,429 |

These are incremental PyTorch allocations for the classifier arms built
in one process, BF16 first. Live bytes are measured after capture and
garbage collection. The build peak includes model construction, optimizer
copies, warmup and capture. RTX keeps about 56–69 MiB more live including
cached workspace. The build peak was lower by 355–400 MiB. Neither metric
measures total device residency or the largest batch that fits.

## Scaling and the GELU control

| Tokens | GPU | BF16 SwiGLU ms | RTX ms in SwiGLU pair | Speedup | BF16 GELU ms | RTX ms in GELU pair | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 14,176 | 0 | 0.721 | 0.647 | 1.114× | 0.684 | 0.638 | 1.073× |
| 16,384 | 1 | 0.818 | 0.667 | 1.225× | 0.735 | 0.660 | 1.115× |
| 32,768 | 0 | 1.733 | 1.338 | 1.296× | 1.477 | 1.329 | 1.113× |
| 65,536 | 1 | 3.269 | 2.526 | 1.295× | 2.713 | 2.526 | 1.075× |

The last two rows repeat the mixed pack's third-block input and upstream
gradient. They test layer throughput only. The width-1,536 GELU MLP has
the same number of projection weights as SwiGLU and uses a different
trained function. We measured its timing in a separate pair.

## Reproduce

Use one visible GPU per process. Prepare the
[image cache and GELU checkpoint](packed_imagenette.md#reproduce) and
[RMSNorm checkpoint](packed_imagenette_rms.md#reproduction) with seed 913.
Only the BF16 attention arm is needed from each training script. The
measurement archive contains the exact schedules for both RTX paths.
The tests used an isolated copy of `c95ea39` with the saved-derivative
changes and benchmark scripts. The commands below use the recorded plans.

```bash
python - <<'PY'
import gzip, json
from pathlib import Path
root = Path("runs/swiglu")
root.mkdir(parents=True, exist_ok=False)
with gzip.open("docs/transformer_stack/packed_swiglu.json.gz") as f:
    cases = json.load(f)["cases"]
for m in (14176, 16384, 32768, 65536):
    for key in ("plan", "control"):
        (root / f"{key}-{m}.json").write_text(json.dumps(cases[f"layer-{m}"][key]))
PY
for m in 14176 16384 32768 65536; do
  args=(--data data/imagenette --checkpoint runs/rms/bf16-913/final.pt
        --tokens "$m" --plan "runs/swiglu/plan-$m.json")
  python -m benchmarks.qualify_vit_swiglu "${args[@]}" --control "runs/swiglu/control-$m.json" \
    --output "runs/swiglu/layer-$m.json"
  if (( m <= 16384 )); then
    python -m benchmarks.qualify_vit_swiglu "${args[@]}" --output "runs/swiglu/classifier-$m.json"
  fi
  python -m benchmarks.diagnose_vit_swiglu "${args[@]}" --gelu runs/imagenette/bf16-913/final.pt \
    --output "runs/swiglu/gelu-$m.json"
done
```

To search locally, run `python -m benchmarks.train_rms_imagenette --tune 16384 --output runs/retune`
and substitute the resulting plan. A different split count may change
FP32 reduction order. The layer check intentionally demands exact equality
with the recorded control. The classifier check uses the selected plan
independently.
