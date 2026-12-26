# One-wave D512 output projection follow-up

The existing three- and four-stage schedules stay in the tuner. Fully unrolling the K512 mainloop and folding the fixed scale into the store won a repeated forward screen on both HOME 5090s. Compiled forward plus backward improved in only one of eight groups. These isolated projection measurements cover 4,096 rows of 512 BF16 inputs and a 512 × 512 BF16 weight.

| GPU | Forward screen µs | Compiled F vs prior | Compiled F+B vs prior | F / B / F+B vs MXFP8 |
|---|---:|---:|---:|---:|
| [0](otrain0.json) | 6.414 → 6.160 | 1.036× | 0.997× | 1.250 / 1.410 / 1.363× |
| [1](otrain1.json) | 6.160 → 5.904 | 0.985× | 0.973× | 1.262 / 1.409 / 1.372× |

Each arm screened four schedules twice and selected by joint time. Both NVFP4 arms crossed three or four K128 stages with two dW tiles, used dw_first and retained the BF16 originals. The MXFP8 arm includes packing. The unrolled plans reproduced the previous forward, both gradients and RNG consumption on seeds 711–713. Each comparison used four interleaved groups of eight samples, 12 replays per sample and four seconds between groups. GPU 1 reversed capture and comparison order. The ratios summarize within-group median times. The backward kernel was unchanged, so the differences in backward timing do not establish a causal effect from unrolling.

## Screens

- Reusing input shared memory for stores allowed 128×128 with one slot, 64×128 or 128×64 with two and 64×64 with four. The original 64×64 with two slots remained competitive. Best parallel TMA on [GPU 0](opanel0.json) took 7.038 µs against 6.414. Best cp.async on [GPU 1](opanel1.json) tied at 6.160 vs 6.158. Different boards ran different transfers.
- [Four stages](oturn0.json) and [three stages](oturn1.json) both favored retaining the ordering barrier, unrolling four producer iterations and three consumer iterations and applying the known 2^-17 multiplier. The last consumer stage drains separately.
- [GPU 0](olanew0.json) and [GPU 1](olanew1.json) tried 36 packing variants each. Three lane maps, 4/8/16 warps, paired BF16 peaks and paired FP8 scale encoding all preserved packed bytes and output across five draws including zero. The best saved at most 0.032 µs over the original packer with the unrolled GEMM. Compiled trials kept the original packer.

The screens timed 16 replays of eight consecutive calls per sample with reused buffers. Store and unroll screens kept 20 samples per arm, packing kept 22. This setup does not predict timing of a single compiled training call reliably.

## Reproduction

Use a disposable copy of this source tree with Torch 2.15.0+cu132 and CuTe DSL 4.9. The patch enables the experimental kernel and the registered comparison only in that copy. Run on idle SM120 cards.

```bash
git apply docs/nvfp4_goal/projection_direct/handoff/turn/unroll.patch
for i in 0 1; do
  export CUDA_VISIBLE_DEVICES=$i
  load=parallel
  args=()
  if [ "$i" = 1 ]; then load=async; args=(--reverse); fi
  python -m benchmarks.probe_projection_overlay "opanel$i.json" --load "$load"
  python -m benchmarks.probe_projection_turn "oturn$i.json" --stages "$((4-i))"
  python -m benchmarks.probe_projection_lanes "olanew$i.json" --stages "$((4-i))"
  python -m benchmarks.compare_projection_handoff "otrain$i.json" --runtime --unroll "${args[@]}"
done
```
