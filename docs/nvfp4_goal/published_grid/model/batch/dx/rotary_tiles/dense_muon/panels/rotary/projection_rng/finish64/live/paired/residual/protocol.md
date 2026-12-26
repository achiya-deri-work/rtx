# Retaining selected BF16 values for MXFP8 evaluation

Use the same HOME decoder and live MXFP8 schedules as the paired loop. Compare the gradient-enabled forward and no-grad forward to no-grad variants which expose selected intermediate results as additional outputs. Keep per-batch validation scores for all 16 batches. Track peak allocation over reference and all candidates. Require exact loss and accuracy pairs against the original compiled forward at every step for a reusable replacement. Control for warmup and for changed weights. A numerical screen is separate from speed qualification.
