# Packed byte training with CuTe attention

The native and shared FA2 evaluations use identical held-out targets. Lower bits per target is better. Deltas subtract FA2 training. Token rates use the median optimizer step after warmup and exclude input staging and validation.

| Task | Arm | Native bits | Δ native | FA2 rescore | Δ rescore | Accuracy | M tokens/s | Speed vs FA2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bidi | fa2 | 1.07378 | +0.00000 | 1.07378 | +0.00000 | 78.364% | 0.790 | 1.000× |
| bidi | triton | 1.07777 | +0.00399 | 1.07576 | +0.00198 | 78.366% | 0.832 | 1.054× |
| bidi | cute | 1.07531 | +0.00153 | 1.07298 | -0.00080 | 78.298% | 0.849 | 1.075× |
| bidi | gain | 1.07684 | +0.00306 | 1.07599 | +0.00221 | 78.283% | 0.845 | 1.070× |
| causal | fa2 | 1.94257 | +0.00000 | 1.94257 | +0.00000 | 59.796% | 0.852 | 1.000× |
| causal | triton | 1.94065 | -0.00192 | 1.93987 | -0.00270 | 59.813% | 0.887 | 1.040× |
| causal | cute | 1.83300 | -0.10958 | 1.83179 | -0.11078 | 62.550% | 0.894 | 1.049× |
| causal | gain | 1.91963 | -0.02294 | 1.91913 | -0.02344 | 60.469% | 0.893 | 1.048× |
| causal_gqa | fa2 | 1.96561 | +0.00000 | 1.96561 | +0.00000 | 59.379% | 0.765 | 1.000× |
| causal_gqa | triton | 1.96528 | -0.00033 | 1.96472 | -0.00089 | 59.400% | 0.827 | 1.082× |
| causal_gqa | cute | 1.96713 | +0.00152 | 1.96665 | +0.00104 | 59.351% | 0.846 | 1.106× |
| causal_gqa | gain | 1.96745 | +0.00184 | 1.96718 | +0.00157 | 59.369% | 0.843 | 1.102× |
