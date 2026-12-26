# SM120 dense projection store ownership

## Layout

Both math groups cover 128 × 128, taking turns over tiles t and t + grid stride. Each group has 128 consumers. Each one holds 128 FP32 accumulator values. The existing tiled MMA partition and STMatrix retile place every local coordinate (r,c) in slice (r // 64, c // 32) at (r % 64,c % 32). A wider slice would use 64 columns. Store the BF16 result to byte offset 2 × ((tile_m × 128 + r) × N + tile_n × 128 + c). Input MMA layouts, scale loads, factor order and K traversal are unchanged.

## Lifetime

| Stage | Producer | Complete | Reader | Release and next writer |
|---|---|---|---|---|
| A/B and scale rings | TMA load warp | mainloop mbarrier | math group for tile t | existing consumer release before next producer |
| C first half | WG0 STMatrix | async proxy fence and barrier 4 | warp 0 TMA store | same issuer waits at acquire, barrier 4 before next WG0 write |
| C second half | WG1 STMatrix | async proxy fence and barrier 5 | warp 4 TMA store | same issuer waits at acquire, barrier 5 before next WG1 write |

C is allocated separately. No shared ranges cross the two groups. With two stages per group, wait for at most one committed read group outstanding before the corresponding slot is reused. With one stage per group, wait for zero. The TMA issuer commits on release. Each group drains at loop exit. Keep the MMA ordering barrier and final drain even if skipping the extra per-tile drain.
