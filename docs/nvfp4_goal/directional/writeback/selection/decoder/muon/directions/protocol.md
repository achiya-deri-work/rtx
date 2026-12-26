# E32 routed training direction test

Use the same HOME card for each token count as the [parent](../protocol.md), with the same resident per-layer schedules, seeds 731–733, initial weights, order of examples, 1,000 updates and validation windows. Keep all optimizer groups, clipping and non-routed calculations unchanged. Reuse the two archived controls.

For each new arm, run both routed forwards on the same activations, assignments, probabilities and current weights. Send one output to the residual stream. Compute the other path's vector-Jacobian product on the actual incoming gradient using its own saved tensors. This switches input, weight and route gradients together. It deliberately uses a surrogate derivative. The NVFP4 path includes its own stochastic draws. Treat the backward contrast as including the saved state, routing estimator and rounding stream.

Use the same full-precision Muon masters for both paths. Check that the bridge reproduces 100 steps of each parent, including loss, accuracy, norms, routes, gradients, generator state and validation. Check the first training prediction against the corresponding forward control, and generator progression against the backward control. Reject nonfinite results or range failures.

Report native and common BF16 validation on both token counts, comparing the two hybrids to each control at step 1,000 and averaged over 800, 900 and 1,000. Also report matched simple effects and interaction per seed. Positive loss changes mean worse results. Look for the same direction across both pools and across seeds before prioritizing a precision change. These arms intentionally compute extra products to isolate error sources. Their runtimes do not estimate deployment performance.
