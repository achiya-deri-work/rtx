# Matched 3,000-step convergence check

[Previous vs new attention backward](../README.md) on the 1B bidirectional
FineWeb-Edu encoder. The new path trained 1.84% faster and finished slightly
behind on held-out loss. One seed supports a stability check. It cannot
resolve whether the small validation difference persists across runs.

![Learning curves and differences](chart.svg)

| Metric | Previous | New |
|---|---:|---:|
| Packed validation loss, step 3,000 | 0.29292 | 0.29494 |
| Packed validation accuracy | 91.182% | 91.130% |
| Packed loss, mean of steps 2,250 through 3,000 at 250-step intervals | 0.30760 | 0.31045 |
| Packed accuracy, same four checks | 90.725% | 90.650% |
| Fixed-length validation loss, step 3,000 | 0.32461 | 0.32739 |
| Fixed-length validation accuracy | 90.406% | 90.232% |
| Training loss, last 250 steps | 0.30323 | 0.30299 |
| Mean pre-clip gradient norm, last 250 steps | 0.38014 | 0.38241 |
| Steady positions/s, steps 101–3,000 | 272,023 | 277,027 |
| Seconds through final validation | 585.2 | 573.1 |
| Seconds including final checkpoint | 594.3 | 579.9 |

Both arms first recorded packed accuracy above 91% and loss below 0.30
at step 3,000. The 250-step cadence limits how precisely the crossing can
be timed. Elapsed time starts after warmup and step-zero validation.
Steady throughput excludes validation, checkpoint saves and bookkeeping.

The optimizer and attention sources in the two snapshots correspond to
[049ab82](https://github.com/achiya-deri-work/rtx/commit/049ab823ce372e5b8bf3fdf0616ae789d944d3d1) (previous)
and [2d140b4](https://github.com/achiya-deri-work/rtx/commit/2d140b4d69a51722f59c4cf136a63b086a007222) (new).
The local Edu trainer and checkpoints remain private.

The new arm ran first on RTX 5090 GPU 1, then the control ran on that
same GPU. Both started from the seed 743 initialization. The trainer
verified all 3,000 input, label, masking and boundary hashes, for
153.6 million training positions per arm. Evaluation used the same
61,600 masked targets over 409,600 held-out positions, with document
boundaries and with fixed windows. Both arms shared the same forward
evaluation path and identical initial scores.

Both used full five-step Muon, FP32 state, LR 0.0003, decay 0.01, global
norm clipping at 1, the linear router, NVFP4 projections and experts,
and MXFP8 attention. The control used backward plan 41 with separate
prenorm derivatives. The candidate used plan 43 plus joint prenorm
derivatives. This comparison measures their combined effect. Both
finished with finite metrics and zero expert scale repairs. The previous
path led on packed loss in three of the last four checks.

[Validation by step](validation.csv) · [Training in 50-step windows](training.csv) ·
[Summary and stream hashes](summary.json)
