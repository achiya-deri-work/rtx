# Optimizer weight preparation on the E128 decoder

To reproduce historical tables, pass `--archive` to `benchmarks.report_situ_bank_finish` or `benchmarks.report_situ_e32_pack`. This checks saved records against the [SHA-256 manifest](archive_sha256.json) including their original source hashes. The default mode checks the current source tree for new measurements.

[Shared expert weight rotation](shared_rht/README.md) · [Independent training replication](../holdout/README.md)

**Moving both directional fits into the optimizer reduced wall time per update on both HOME RTX 5090s.** The revised implementation won all eight groups against fresh packing and all eight against the previous checked optimizer writer. Compared with the previous writer the gain was 0.59% with AdamW and 0.08% with Muon. The latter was consistent but small enough that another machine or graph could reverse it.

## Full training

Four blocks, D768, E128, H128, top four, shared H512, 64 × 512 TinyStories byte targets per update, seed 711. All three arms use the same compiled model recipe. Attention uses BF16 with QK norm. QKV, O, shared and routed SiTU projections use NVFP4 forward and backward. Only the routed experts change how weights are prepared. AdamW ran on GPU 0 and five-step Muon with AdamW on remaining parameters ran on GPU 1.

| Optimizer | Fresh NVFP4 | Previous packed | Grouped packed | Grouped vs fresh | Grouped vs previous | Live saving vs fresh |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 25.932 ms | 25.640 ms | 25.494 ms | 1.0162× | 1.0059× | 123.7 MiB |
| Muon | 27.982 ms | 27.603 ms | 27.582 ms | 1.0151× | 1.0008× | 124.4 MiB |

Medians of 16 windows of 100 training steps per arm, including clipping, update, metric readback and per-step range checks on both packed paths. Ratios are medians across four interleaved groups. Setup, validation, checkpoint I/O and logging are excluded. Live allocation is the change through the first 100 steps, sensitive to construction order. The [1.30× target versus full MXFP8](../restart/README.md) was measured separately. Do not multiply the ratios from separate trials.

| Optimizer | Phase | Fresh | Previous packed | Grouped packed |
|---|---|---:|---:|---:|
| AdamW | Forward | 9.020 ms | 8.659 ms | 8.648 ms |
| AdamW | Backward | 13.147 ms | 13.133 ms | 13.149 ms |
| AdamW | Optimizer | 3.711 ms | 3.789 ms | 3.631 ms |
| Muon | Forward | 9.112 ms | 8.784 ms | 8.799 ms |
| Muon | Backward | 12.774 ms | 12.771 ms | 12.789 ms |
| Muon | Optimizer | 6.053 ms | 5.998 ms | 5.956 ms |

Phase diagnostics are medians of CUDA event samples from the final update of each window. They do not sum to the median wall time. The main saving against fresh packing comes in forward. The fresh implementation makes both layouts there, so both backward passes already have their weight inputs. Changing publication time removes no backward GEMM or gradient transform.

[All ratios and group results](ratios.csv) · [Times and percentiles](timings.csv) · [Protocol](protocol.md) · [E32 comparison and allocation control](e32/README.md)

## Which work moved

The original optimizer adapter computed clipping twice and rebuilt the AdamW scalars. AdamW also ran the older sequence of per-bank peak reductions and flag operations. The [grouped update](../../../../../benchmarks/situ_bank_finish.py) shares one global clip and one set of scalars across the update. AdamW and Muon both retain the two independent weight fits, on-chip BF16 rounding, FP32 masters, existing moments or momentum, and 4/6 scale choice. Muon retains all five iterations.

For each layer one contiguous allocation holds gate/up and down summaries. Each segment ends in one history word and three alignment words. The last optimizer tile writes the same disjoint warp summaries as before. Each tile reads the previous peak for its bank and fits 1×16 blocks in both directions. A stream boundary separates the producer grid and the reductions. One reduction grid reads 2,048 summaries per CTA for AdamW or 1,024 for Muon. The final grid uses one 256-thread block per bank to publish the factor used, the next peak and a sticky range flag. The next forward cannot see a partial publication. Captured addresses are stable across replay and restore.

There is **no remaining weight-side Hadamard or MS-EDEN pass** in the measured routed recipe. The [operand map](../README.md) shows that input gradients use unrotated column-fitted weights and a corrected quantized gradient. Weight gradients multiply current gradients by saved activations. Their matching Hadamard transforms act on the shared token axis. Rotating a weight alone would change the product. Introducing a matched rotation on the input-gradient reduction axis would be a different numerical experiment and leave the token-axis work intact.

## Correctness

The previous and grouped packed implementations produced identical training metrics and validation scores. Each of the six trajectories matched its archived reference at all 1,700 steps and all 17 evaluations. The packed arms also matched byte for byte at steps 100, 500, 900, 1,300 and 1,700 across model, FP32 optimizer state, scale history, packed layouts and RNG. Ordinary training required no repairs. Fresh packing uses the current peak divided by 1,536. Both packed schedules use the previous peak divided by 768. The comparison with fresh packing therefore includes a difference in rounding.

Separate [AdamW](resume0.json) and [Muon](resume1.json) checks injected eight range violations per optimizer, tested recovery and compared restored graphs at steps 100, 101 and 108. Restore rebuilds packed layouts from the masters and the saved active scales. These results apply to the experimental trainer. Public defaults are unchanged.

## Reproduction

Use the [existing environment and byte file](../../method.md), the original device assignments and archived controls. The [comparison](../../../../../benchmarks/compare_situ_bank_finish.py) and [restart check](../../../../../benchmarks/check_situ_bank_finish.py) write to new paths. Use storage with room for a temporary 2 GB checkpoint per running job. Run the report without a path to audit the archived records.

```bash
set -e
export PYTHONPATH="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for gpu in 0 1; do
  export CUDA_VISIBLE_DEVICES=$gpu
  opt=adamw
  if ((gpu)); then opt=muon; fi
  python -m benchmarks.compare_situ_bank_finish "$opt" "$out/$opt.json"
  python -m benchmarks.check_situ_bank_finish "$opt" "$out/resume$gpu.json"
done
CUDA_VISIBLE_DEVICES='' python -m benchmarks.report_situ_bank_finish "$out"
```
