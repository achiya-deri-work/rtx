# Does independent expert RMS transfer to the E128 decoder?

Repeat the [holdout experiment](../protocol.md) on the same RTX 5090 (GPU 1) for Muon seeds 721, 722 and 723. Reuse the original shape-scaled arms as controls. Each pair trains for 3,000 updates at 32,768 tokens per step. Preserve the original initialization, corpus order, evaluation splits, per-step checks, delayed weight scaling, clipping, depth scaling and precision policies. Only routed gate, up and down change to the measured RMS 0.2 before the learning rate. Each nonzero logical 128 × 768 or 768 × 128 matrix receives its own scale. Dense QKV, output and shared projections keep the original grouped Muon rule. Remaining parameters keep AdamW.

Report normalized minus original native loss and accuracy per training precision at step 3,000 and over the five late checkpoints. Use the same two evaluation splits. Prefer a lower mean loss and higher accuracy on both splits. Report NVFP4 versus equally normalized MXFP8 with the frozen Muon limits and the previous last-block and common readouts. The primary readout for the scaling intervention is native. Recheck the source data and initial weights. Require the first pre-update loss, accuracy and gradient norm to match. Report throughput including packing and checking for each full-model recipe. Compare clocks descriptively across studies.

## Layout and ordering

```
One 512-thread CTA per logical matrix. Each warp w has lanes l.
entry = 98304 × matrix + 2048 × iteration + 128 × w + 4 × l + component
16 warp sums → 16 FP32 shared values → CTA barrier → warp 0 → scalar per matrix
direction + scalar + master → updated master + BF16 model + optional compact peaks
```

The first reduction sums the squares of the rounded BF16 directions in FP32. There are 48 iterations with four components per lane. Each writeback CTA owns 1,024 weights in one logical matrix. The NVFP4 packer reads BF16 scratch using the previous bank maximum. The grouped finalizer consumes all peak partials after all banks have completed. The MXFP8 source is the BF16 model parameter. No physical weight transposes or shared state across captures.
