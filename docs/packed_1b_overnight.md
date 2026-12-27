# Matched prepacked Muon study on a 1B bidirectional encoder

[Trainer](../benchmarks/train_packed_1b.py) · [Paired CSV export](../benchmarks/compare_packed_1b.py)

| Arm | Routed and shared SiTU, QKV and O | Attention core | RMSNorm before QKV |
|---|---|---|---|
| nv | NVFP4 | BF16 SDPA | separate |
| nv_norm | NVFP4 | BF16 SDPA | fused packed producer |
| nv_mxattn | NVFP4 | MXFP8 | separate |
| mx | MXFP8 | MXFP8 | separate |
| nv_norm_mxattn | NVFP4 | MXFP8 | fused packed producer |
| mx_norm | MXFP8 | MXFP8 | fused packed producer |

The last two rows form a follow-up pair. Both use the original initialization and masked stream. They vary the projection and expert precision together, including the format emitted by the producer. Compare nv_norm_mxattn with nv_mxattn to isolate the producer change on the same board. Both follow-up arms record the full control diagnostics. Run the CSV exporter on the follow-up directory separately from the original four arms.

Compare nv_norm with nv for the producer and nv_mxattn with nv for the attention change. Compare mx with nv_mxattn for the remaining matrix precision change. The two controls, nv and mx, differ in both core and matrix precision. Both use Muon. A difference between them cannot establish that Muon caused the gap.

The encoder has 12 layers of width 1024, 16 heads of width 64, QK RMSNorm and split-half FP32 RoPE tables. Each layer has 100 routed experts, top four, and one shared expert, all with gated width 256. Counting the full tied embedding and router gives 98,672,344 active parameters out of 1,004,642,008. Each batch has 25 sequences of length 512 and 512 assignments per expert. Routing uses five sample-local Sinkhorn iterations followed by pooled native pricing and repair. The router, residuals, normalization, tied embedding and readout keep their usual arithmetic. All arms use SiTU in the shared and routed experts. The MX arms use the existing SiTU adjoint instead of the throughput harness's default SwiGLU.

One common model state and a precomputed masked TinyStories stream are verified by hash before binding. The initial seed is 742. All arms restart training RNG at 933 after warmup. The different kernels can consume different rounding draws. Each run uses 10,000 updates, 128,000,000 input tokens and 19,250,000 masked targets. Validation uses a disjoint fixed 16-batch tail with 30,800 targets. All arms use the same 77 masked bytes per sequence. This is one paired seed.

The optimizer uses prepacked weights with FP32 masters and moments, five Muon iterations, 0.95 Nesterov momentum, per-head QKV and separate gate/up matrices. The base LR is constant at 0.0003 with AdamW RMS matching, weight decay 0.01 and global norm clipping at 1. Other parameters use AdamW. NVFP4 routed experts publish independent 1×16 fits in both orientations with delayed outer scales. Balanced tuning precedes full-graph compilation and capture. Training and validation both replay the training graph. Validation skips updates and restores RNG state.

## Reading a run

- `common.json` contains the shared seed, dimensions and SHA-256 hashes. Each arm has a manifest, tuning plans, `metrics.jsonl` and `steps.csv`. CSV fields in order are update, loss, accuracy, pre-clip norm, clip multiplier, elapsed seconds and cumulative scale repairs. Step times exclude diagnostics and checkpoints.
- Validation runs at step zero and every 250 updates. Both controls also record diagnostics at 1, 50, 100 and every 500 updates. A probe at zero provides the starting comparison.
- `probe-*.pt` holds fixed held-out activation and activation-gradient statistics for all layers, along with top-four expert IDs. Features are grouped into contiguous 64-channel blocks or by expert for dispatch. These blocks only correspond to attention heads in head space. The eager probe uses a separate autograd pass. Compare its gradients separately from the training batch.
- `update-*.pt` holds actual training gradients before clipping, the clip multiplier, per-matrix clipped RMS, FP32 momentum after the update, master changes and update direction with decoupled decay removed. Statistics are mean, RMS, minimum, maximum, zero fraction and raw fourth moment divided by squared second moment. The sample axis contains gradient, momentum and update direction at up to 256 fixed coordinates per matrix. Sampled cosines are estimates. At later steps they include trajectory drift. Gain compares update norm to lookahead norm and includes the learning rate.
- Rolling restart checkpoints are written to the work volume every 1,000 steps. Each completed run writes its final checkpoint and `done.json` to the output directory. Checkpoints contain the optimizer state with packed masters, ordinary parameters, RNG and the step cursor. The identical work directory supplies the data, initialization and tuning records.

Run the following from the RTX checkout, with RUN set to the output root. The CSV exporter processes only complete paired diagnostic files.

```bash
python -m benchmarks.compare_packed_1b "$RUN" "$RUN/summary"
```
