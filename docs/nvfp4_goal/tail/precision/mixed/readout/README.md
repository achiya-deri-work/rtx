# What can we recover at fixed NVFP4 weights?

Changing the gate/up and V/O projections together to MXFP8 improved validation loss on all 12 checkpoints. The four seeds supply the independent observations at each step. At step 2,800 the combined change recovered 64% of the mean loss reduction obtained by evaluating every hidden linear in BF16.

[Effects and paired intervals](effects.csv) · [Training study](../README.md) · [Snapshot procedure](../../step_loss/README.md)

| MXFP8 forward substitution | 500 | 1,500 | 2,800 |
|---|---:|---:|---:|
| Gate and up | −0.001269 | −0.000528 | −0.000535 |
| V | +0.000139 | −0.000238 | −0.000211 |
| O | −0.000715 | −0.000324 | −0.000445 |
| V and O | −0.000509 | −0.000432 | −0.000707 |
| Gate, up, V and O | −0.001904 | −0.001236 | −0.001292 |
| Down | −0.000653 | −0.000257 | −0.000304 |
| All hidden linears in BF16 | −0.003631 | −0.001809 | −0.002019 |

Entries are mean loss changes in nats per byte against evaluating the same weights in their native NVFP4 recipe. Each cell uses four paired seeds, each with the same 65,536 held-out targets. At 2,800 the paired 95% interval for the joint gate/up and V/O change was [−0.001720, −0.000863]. Its departure from the sum of the separate effects was −0.000050 [−0.000765, +0.000666]. These observations do not establish a persistent interaction.

The baseline is the NVFP4 model trained with five-step per-head QKV Muon. Restore the archived parameters, verify the full state hash and final trajectory identity, then require exact reproduction of the original native and common BF16 evaluations. Check weights and RNG after all changes. The down-only intervention recomputes SiTU from the original BF16 preactivation save before the MXFP8 down product. This changes the gated representation as well as the GEMM. The trials use dynamic training operators and make no inference throughput claim.

Use the [matched training environment](../protocol.md) and set states to the directory of private [snapshot replays](../../step_loss/README.md). Start from a fresh results directory.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.eval_tail_mixed "$states" --shard 0 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.eval_tail_mixed "$states" --shard 1 &
b=$!
wait "$a" && wait "$b" || exit 1
python -m benchmarks.eval_tail_mixed
```
