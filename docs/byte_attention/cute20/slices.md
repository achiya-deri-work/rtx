# Causal prediction by repeated context

All checkpoints were scored with BF16 FA2. The extra validation sample uses windows 96 through 127 of the same 160-window holdout, separated from the original windows by a document boundary. This analysis was chosen after seeing the first causal MHA result.

For each next-byte target, take the four preceding bytes in this packed segment. A context is new if there are fewer than four preceding bytes or the context has never occurred in that segment. For a repeated context, compare the target with the byte that followed its most recent occurrence. The same and changed columns distinguish these outcomes. These labels are computed for analysis only.

Values are bits per target. Lower is better. The change column subtracts the FA2-trained model on the same task, seed and sample.

## Original sample

523,985 targets including 355,815 new contexts, 105,484 repeated contexts with the same continuation and 62,686 with a changed continuation.

| Task | Seed | Training | Overall | Change | New | Same | Changed |
|---|---:|---|---:|---:|---:|---:|---:|
| causal | 923 | fa2 | 1.94729 | +0.00000 | 1.92764 | 1.14876 | 3.40249 |
| causal | 923 | triton | 1.94256 | -0.00472 | 1.92530 | 1.13099 | 3.40624 |
| causal | 923 | cute | 1.83504 | -0.11225 | 1.89538 | 0.64987 | 3.48688 |
| causal | 923 | gain | 1.90218 | -0.04511 | 1.91610 | 0.94606 | 3.43209 |
| causal | 927 | fa2 | 1.93786 | +0.00000 | 1.91907 | 1.13449 | 3.39634 |
| causal | 927 | triton | 1.93718 | -0.00067 | 1.91848 | 1.14085 | 3.38336 |
| causal | 927 | cute | 1.82855 | -0.10931 | 1.88701 | 0.65074 | 3.47862 |
| causal | 927 | gain | 1.93608 | -0.00178 | 1.91677 | 1.13722 | 3.38995 |
| causal_gqa | 923 | fa2 | 1.96454 | +0.00000 | 1.94573 | 1.16126 | 3.42304 |
| causal_gqa | 923 | triton | 1.96425 | -0.00029 | 1.94577 | 1.15894 | 3.42427 |
| causal_gqa | 923 | cute | 1.96595 | +0.00141 | 1.94651 | 1.16251 | 3.42825 |
| causal_gqa | 923 | gain | 1.96640 | +0.00186 | 1.94768 | 1.16171 | 3.42675 |
| causal_gqa | 927 | fa2 | 1.96668 | +0.00000 | 1.94683 | 1.16258 | 3.43239 |
| causal_gqa | 927 | triton | 1.96518 | -0.00149 | 1.94490 | 1.16133 | 3.43295 |
| causal_gqa | 927 | cute | 1.96734 | +0.00067 | 1.94747 | 1.16245 | 3.43460 |
| causal_gqa | 927 | gain | 1.96796 | +0.00129 | 1.94811 | 1.16292 | 3.43532 |

## Fresh sample

523,976 targets including 356,062 new contexts, 105,993 repeated contexts with the same continuation and 61,921 with a changed continuation.

| Task | Seed | Training | Overall | Change | New | Same | Changed |
|---|---:|---|---:|---:|---:|---:|---:|
| causal | 923 | fa2 | 1.97607 | +0.00000 | 1.95670 | 1.22482 | 3.37344 |
| causal | 923 | triton | 1.97515 | -0.00092 | 1.95703 | 1.21816 | 3.37514 |
| causal | 923 | cute | 1.85392 | -0.12215 | 1.92386 | 0.68866 | 3.44640 |
| causal | 923 | gain | 1.92469 | -0.05139 | 1.94387 | 1.00257 | 3.39284 |
| causal | 927 | fa2 | 1.98230 | +0.00000 | 1.95802 | 1.25013 | 3.37526 |
| causal | 927 | triton | 1.98328 | +0.00097 | 1.95968 | 1.25117 | 3.37214 |
| causal | 927 | cute | 1.86123 | -0.12107 | 1.92834 | 0.70960 | 3.44666 |
| causal | 927 | gain | 1.98401 | +0.00171 | 1.95890 | 1.25735 | 3.37231 |
| causal_gqa | 923 | fa2 | 1.99734 | +0.00000 | 1.97721 | 1.24705 | 3.39737 |
| causal_gqa | 923 | triton | 1.99298 | -0.00435 | 1.97453 | 1.23547 | 3.39577 |
| causal_gqa | 923 | cute | 1.99381 | -0.00353 | 1.97432 | 1.24106 | 3.39441 |
| causal_gqa | 923 | gain | 1.99651 | -0.00083 | 1.97673 | 1.24426 | 3.39790 |
| causal_gqa | 927 | fa2 | 2.01234 | +0.00000 | 1.98660 | 1.28219 | 3.41019 |
| causal_gqa | 927 | triton | 2.00536 | -0.00698 | 1.98271 | 1.26289 | 3.40649 |
| causal_gqa | 927 | cute | 2.00885 | -0.00349 | 1.98269 | 1.27725 | 3.41159 |
| causal_gqa | 927 | gain | 2.00959 | -0.00275 | 1.98561 | 1.27242 | 3.40937 |
