# E36 projection and SiTU attribution

Fill the missing three cells of the E36 two-by-three study. Keep the original 600 updates per arm, 7,680 tokens per update, six D768 layers, 36 experts of width 128, top six, shared H768, router and optimizer settings. Use seeds 711–713 in cyclic policy order on the original GPU per optimizer. The two NVFP4 SiTU cells use the same shared path. Only the outer scale of the routed weights changes. Use the archived source for the training step and clear compiler guards between independent models.

| QKV and O | MXFP8 SiTU | Dynamic NVFP4 SiTU | Fixed NVFP4 SiTU |
|---|---|---|---|
| MXFP8 | Original MXFP8 | New | New |
| NVFP4 | New | Original dynamic | Original fixed |

Within optimizer, seed and NVFP4 scale policy, compare native and common BF16 readouts against all-MXFP8 at step 600 and averaged over steps 400–600. Report the interaction and the marginal effect of each factor averaged over both orders of changing precision. Use paired one-sided 95% bounds on native endpoint loss and accuracy against the original MXFP8 sample standard deviations. Also compare projection-only to MXFP8 and both SiTU-only recipes to MXFP8. The endpoint evidence and the two interventions are exploratory. Show all seeds, including reversals. Report steady training performance, peak allocation and pre-clip gradient metrics separately. Keep gradient instrumentation out of the timed trajectories.
