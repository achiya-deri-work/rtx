# E32 exact scale comparison

Use the [direct derivative schedule](../directional/writeback/transfer/finish/backward/gate/floor/adjoint/protocol.md) as the incumbent. Keep the same six-product MXFP8 control, prepared weights, clipping, AdamW and per-update random stream. Apply the directed multiply to all three producers (row scatter, token transpose and derivative, key `rtd`) on both shapes. This key gave the lowest backward median in both preliminary screens.

Check all nonnegative FP32 inputs from +0 to +infinity against the existing integer producer and a literal PTX division with RN rounding, truncation to four mantissa bits and subnormal flushing. Reject changed gradients, outputs, optimizer state or RNG on the replay checks. Use the original four groups, spacing, sweep and seeds, then repeat with reversed graph construction. Reverse measurement order on GPU 1. Count gains per group and per card, separate from 1.35× over MXFP8. Keep public defaults unchanged.
