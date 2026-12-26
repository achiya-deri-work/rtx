# CuTe normalization after the last Newton–Schulz iteration

Target the [explicit RMS training reference](../exact/README.md) with the existing H128 D512 E32 schedules. Preserve the five polynomial steps and the BF16 direction. Check zero directions, fresh inputs on replay, FP32 masters, BF16 rounded weights, delayed scaling, both packed weight orientations and range checks. Verify that a live decoder reproduces both precision trajectories. Preserve the original shape rule for comparison.

## Ownership

```
matrix b → 16 warps w → 32 lanes l → 32 vectors t → 4 BF16 entries j
index = b × 65536 + 128w + 4l + 2048t + j
BF16 byte address = base + 2 × index
FP32 sum of squares → partial[b,w] → same multiplier on all b entries
gate/up b = 2 × expert + projection, down b = expert
```

## Lifetime

```
last application → BF16 direction → FP32 reduction → writeback → scale finalization
                  └───────────────────────────────────┘
```

The launch boundary separates the final direction, partial sums and master writes. Each warp reads 16 partials. The next iteration uses the prior bank maximum as its outer factor. No shared state crosses optimizer instances.

Time a captured routed layer on both HOME 5090s. Compare the original shape rule, explicit split reference and optimized normalization. Measure optimizer and full routed layer (forward, backward, optimizer with publication) separately. Restore inputs and state before timed sequences. Use the same resident plans. Use 2% as a timing screen. Include any extra packing and scale updates. Keep quality choices out of scheduling decisions. Report potential losses as well as gains.

## NVFP4 packing

```
CTA 64 × 64 → 512 threads each updating 2 × 4 contiguous entries
row = thread // 16 + 32t, column = 4(thread % 16)
word address = 32row + ((column/2 + pair) XOR 4(row % 8))
rounded master pairs + 16 warp maxima → CTA barrier → 4 compact maxima + 16 × 16 dual fits
two 512-word payload arrays + two 256-word scale arrays → CTA barrier → both global layouts
```

The pack CTA owns a disjoint master tile and four unique peak slots. It only reads the previous maximum in the final slot. The publication kernel replaces that slot after all pack CTAs finish. There is no overlapping shared-memory reuse. The alternate path writes BF16 scratch, finalizes the scale and calls the existing directional encoder separately.
