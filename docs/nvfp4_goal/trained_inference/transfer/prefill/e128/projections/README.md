# Where to use MXFP8 on an NVFP4-trained E128 model

[Interactive comparison](index.html) · [Study design](protocol.md) · [Quality and memory](quality.csv) · [Paired timings](timing.csv) · [QKV and output effects](effects.csv)

**Final QKV alone is the first mixed option to try at 4K–8K.** It reduced loss in all four long-input comparisons and captured 70–92% of the benefit of changing both final attention projections. It added 0.79 MiB of packed storage. The measured 1.17–1.59% latency increases fall inside the timing threshold. Accuracy improved in three long-input comparisons and fell by 0.013 percentage points for Muon at 8K.

**For more consistent accuracy, all four attention blocks helped on both checkpoints at every size.** This closed 38–50% of the NVFP4 to MXFP8 loss gap, with accuracy gains of 0.008–0.103 percentage points. At 4K–8K that cost 7.73–10.36% latency relative to NVFP4. Full MXFP8 had the lowest loss of the seven choices in all ten comparisons. Keep the choice explicit.

## Results by shape

Latency columns show the percentage change from the full NVFP4 model. Positive values mean slower. An asterisk marks measurements of at least 2% in speed with all four groups agreeing. The two speed columns come from independent head-to-head comparisons with full MXFP8. Recovery is the reduction in loss from NVFP4 divided by the difference between NVFP4 and MXFP8 losses. All rows use the same expert precision as NVFP4 except the full MXFP8 reference.

| Checkpoint | Tokens | Final QKV Δ | Final pair Δ | All attention Δ | Final pair vs MX | All attention vs MX | Final pair recovery | All attention recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 8,192 | +1.43% | +2.71% * | +7.73% * | 1.107× | 1.056× | 22.8% | 42.5% |
| AdamW | 4,096 | +1.59% | +0.48% | +9.46% * | 1.177× | 1.081× | 18.4% | 44.3% |
| AdamW | 2,048 | -0.02% | +0.13% | +6.13% * | 1.130× | 1.069× | 25.2% | 40.3% |
| AdamW | 512 | +2.54% * | +0.48% | +0.67% | 1.022× | 1.020× | 20.5% | 48.3% |
| AdamW | 128 | -2.11% * | +0.42% | +3.49% * | 0.997× | 0.968× | 29.0% | 42.4% |
| Muon | 8,192 | +1.48% | +1.61% | +8.24% * | 1.133× | 1.064× | 21.7% | 38.3% |
| Muon | 4,096 | +1.17% | +1.53% | +10.36% * | 1.150× | 1.057× | 24.1% | 44.4% |
| Muon | 2,048 | +0.66% | +0.90% | +2.19% * | 1.044× | 1.034× | 19.7% | 50.3% |
| Muon | 512 | +0.62% | +4.44% * | +3.41% * | 0.987× | 0.998× | 14.0% | 47.8% |
| Muon | 128 | -2.81% * | -0.68% | +2.46% * | 0.989× | 0.959× | 10.0% | 44.4% |

At 128 tokens, final QKV alone reduced latency by 2.1–2.8% across these two checkpoints and lowered loss slightly more than the final pair. The timing advantage did not repeat at 512. At 512–8,192 tokens it accounted for 70–100% of the loss reduction from changing both projections. These are ratios of separate changes. The [interaction column](effects.csv) records how far the combined gain differs from the sum of the two isolated gains.

Changing both final products lowered loss on 10/10 comparisons and improved accuracy on 8/10. Changing only the first attention block lowered loss on 7/10 and improved accuracy on 2/10. Changing only final O lowered loss on 7/10 and improved accuracy on 5/10. These are descriptive counts across overlapping samples. An independent checkpoint series is needed to estimate how often each effect will repeat.

Model parameters and buffers occupy 89.92 MiB for NVFP4, 90.71 MiB for final QKV, 90.98 MiB for both final projections, 94.14 MiB for all attention and 163.75 MiB for full MXFP8. This excludes live activations, CUDA Graph allocations and workspaces.

## What was held fixed

We restored the two [FP32-router E128 prefill checkpoints](../README.md) trained with NVFP4, one with Muon plus AdamW and one with AdamW only. Both use seed 711, 3,000 updates and the same TinyStories byte windows. These are earlier training runs than the [mixed training comparison](../../../../../published_grid/model/batch/dx/rotary_tiles/dense_muon/panels/rotary/projection_rng/last_forward/README.md). Evaluate arithmetic within each checkpoint. The two optimizers used different 5090s.

Each four-block decoder has 165.6M parameters, D768, 12 heads of width 64, RMS prenorm, QK normalization, FP32 RoPE and causal BF16 attention. Each block routes to four of 128 SiTU experts of width 128, with a shared branch of width 512. The input embedding and output head share weights. We freeze those weights, use the same router policy and keep experts in NVFP4 for every mixed variant. Changing attention can still change the selected experts. Only the full MXFP8 control also changes expert arithmetic.

| Code | MXFP8 products |
|---|---|
| nv | None |
| qkv | Final block QKV |
| o | Final block output projection |
| last | Both final attention projections |
| first | Both first attention projections |
| attention | QKV and output projection in all blocks |
| mx | All attention, shared and routed projections |

Each measurement covers prefill from GPU-resident input IDs through logits. Balanced routing has a single pool for the whole batch. Compare within rows because changing the pool can affect dispatch. Inputs at 512, 2,048, 4,096 and 8,192 tokens have 1, 4, 8 and 16 sequences respectively. Each measurement uses all 1,024 held-out 512-target windows. At 128 tokens the test takes the first 128 targets per window. Scores across pool sizes reuse data. These results cover batched prefill only. They do not establish behavior for independent requests, KV caching or incremental generation.

## Timing and validation records

The controls reproduced all original eager and compiled hashes, losses and accuracies at all five sizes. Fullgraph execution uses an independent CUDA Graph per case. Replay with two input batches must match compiled output before timing. We verified the graph output hash again after each timing series. The graphs and all seven snapshots were resident together.

Each pair has four groups in the order ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. Labels are reversed on GPU 1. Each observation averages 16 replays. The [timing table](timing.csv) includes p50, p95 and p99 across the 16 observations per arm and the range of the four within-group ratios. The primary speed uses the median of reference time divided by candidate time in each group. In both raw timing formats the internal label `nv` identifies the first slot. Use the file's `reference` field to identify its actual precision.

| Checkpoint | Scores and preparation | Against NVFP4 | Against MXFP8 |
|---|---|---|---|
| AdamW | [Scores](quality0.json) | [Samples](nv0.json) | [Samples](mx0.json) |
| Muon | [Scores](quality1.json) | [Samples](nv1.json) | [Samples](mx1.json) |

## Reproduction

Follow the [parent study](../protocol.md) for environment, snapshots and tuning caches. Use copies of each journal and the corresponding original GPU. The runner checks the recorded model, weights, device, data and router settings. It compares eager hashes, expert plans, compiled hashes, loss and accuracy to the archived controls. The current source fingerprint is stored independently because the shared training code has changed since the originals were written. The new runs require an unchanged trial journal.

Run the following in separate shells for AdamW on GPU 0 and Muon on GPU 1. Set `work` to the parent study working directory and `out` to a fresh output directory.

```bash
export CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
mkdir -p "$out"
cp -a "$work/cache$i" "$out/cache$i"
python -m benchmarks.prefill_e128_projections "$opt" "$work/$opt.pt" "$out/cache$i" "$out"
# After both devices finish
python -m benchmarks.report_e128_projections --out "$out"
```

The [runner](../../../../../../../benchmarks/prefill_e128_projections.py) calls `rtx.inference(tune_shared_input=True)` and packs projections once. Its filter checks the module type and name so that only ordinary linear layers chosen for MXFP8 are converted. The snapshot keeps the tied head and has independent storage. Preparation includes the benchmark model adaptation. First-call timings use a populated cache and share compilation within each worker. See the [original study](../README.md) for cold search costs.
