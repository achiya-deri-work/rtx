# Shared input preparation in frozen MoE inference

[Original trained prefill](../README.md) · [Training checkpoint and validation protocol](../protocol.md)

The original benchmark tuned the routed bank but used a fixed shared expert. The new comparison uses the same two 82M Muon checkpoints and the same GPU assignments. Evaluate 128, 512 and 8,192 tokens with the segmented quota threshold set to 512 in **every** arm. Compare complete compiled prefill from tokens to logits. The work includes the learned router, six layers, BF16 attention, normalization and the tied vocabulary head.

| Arm | Routed and shared SiTU | QKV and O |
|---|---|---|
| fixed | Packed NVFP4, tuned routed, fixed shared TMA | Packed NVFP4 |
| separate | Packed NVFP4, independently tuned routed and shared, two input preparations | Packed NVFP4 |
| nv | Same decisions as separate, one token peak reduction and shared row equalizers | Packed NVFP4 |
| mx | Packed MXFP8, six combinations of routed vectorization and shared gate tiles | Packed MXFP8 |
| bf16 | Compiled BF16 reference | BF16 |

In the nv arm, gather reads the native SiTU packed payload and swizzled scales used by the shared expert. The last partial 128-row tile stays allocated, since its live scales can be anywhere within that tile. If the routed tuner chooses direct scatter, each bank still encodes its own input. Both paths use the same global input factor and distinct weight factors. The probe is private to the comparison. The new shared-expert search is part of the experimental inference snapshot.

Check the checkpoint weights, device, data hashes and initialization against the archive. Check every arm against its own earlier eager and compiled logit fingerprints. The three NVFP4 arms must all reproduce the original NVFP4 result including the held-out compiled loss and accuracy. Check changed-input replay before timing and repeat the fingerprint check afterward.

Start from a copy of the previous per-device prefill cache. The setup pass includes search for new shared shapes, with the same extensive policy as the other families. Previously tuned shapes are cache hits. A fresh process must reproduce the same decisions and leave the trial journals unchanged. Record model preparation, first and subsequent eager calls, compilation and warm replay separately. The first and subsequent eager calls are individual synchronized observations.

Pair nv against each other arm in four interleaved groups with four seconds between groups and reversed labels on the second GPU. Each sample averages 16 graph replays. Report all four ratios, the paired median and latency percentiles. The direct measure of input reuse is nv versus separate. The comparison against fixed also includes the change of shared schedule. The preserved MXFP8 and BF16 arms use the original arithmetic policies.

## Reproduce

Use the [original checkpoint storage and setup](../protocol.md) with one idle HOME GPU per run. Set `root` to a fresh local directory, `storage` to the directory containing the transfer checkpoints and prefill caches, and `i` to the HOME index. Run the focused tests before measuring. Keep both raw setup and reload files.

```bash
export CUDA_VISIBLE_DEVICES="$i" PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
python -m pytest -q tests/test_frozen_banks.py tests/test_frozen_situ.py tests/test_eden_inference.py tests/test_frozen_mx_shared.py tests/test_trained_moe_prefill.py
run="$root/run$i"
mkdir "$run" && cp -a "$storage/prefill-cache$i" "$run/cache"
python -m benchmarks.compare_frozen_banks "$storage" "$run/cache" "$run/setup.json" --shard "$i"
python -m benchmarks.compare_frozen_banks "$storage" "$run/cache" "$run/timing.json" --shard "$i" --reload "$run/setup.json"
```

After both devices finish, `python -m benchmarks.report_frozen_banks "$root"` recomputes the paired ratios and exports timings, scores and startup observations.

## Routing compilation

In a separate process after the original comparison, give the probe its own copy of the populated cache. Keep the six-layer snapshots alive. Prime all three shapes with independent compilations, then repeat independent, shared, shared, independent on GPU 0. GPU 1 reverses the measured order. Clear only the live code lookup between snapshots. The probe checks the original logits and two changed inputs for each shape. It requires the original tuning journal signature and counts calls to the static compiler. The report omits the primer.

```bash
cp -a "$run/cache" "$run/probe-cache"
python -m benchmarks.probe_situ_routing_compile "$storage" "$run/probe-cache" "$run/setup.json" "$run/start.json" --shard "$i"
python -m benchmarks.report_frozen_banks "$root" --shards "$i"
```
