# Forward without backward weight preparation

Keep both layouts in forward for fresh square training when optimizing combined throughput. Both workloads exceed 1.35× MXFP8 for backward and combined, and both miss forward alone. [Optimizer-prepared weights](../recheck/README.md) still clear each phase separately.

The [driver](../../../../benchmarks/check_situ_defer_banks.py) keeps the packed BF16 maximum scan, 16×16 square 4/6 fit and the two forward GEMMs. Only the forward weight orientation is written. Both transposes consume packed words and scales in backward with an explicit incoming gradient dependency. The same six-product MXFP8 and compiled two-layout NVFP4 controls use the [parent timing protocol](../README.md). All NVFP4 outputs, gradients and generator states matched bytewise on changed inputs, zero rows, changed weights and reassigned tokens. These are isolated expert layer measurements with preassigned routes and no optimizer.

| Experts | GPU | F / MX | B / MX | F+B / MX | F / joint NV | B / joint NV | F+B / joint NV |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [64](late0.json) | 0 | 1.325× | 1.800× | 1.627× | 1.046× | 0.957× | 0.989× |
| [64](lateb1.json) | 1 | 1.288× | 1.808× | 1.619× | 1.046× | 0.952× | 0.987× |
| [128](lateb0.json) | 0 | 1.175× | 1.889× | 1.595× | 1.054× | 0.946× | 0.990× |
| [128](lateb1.json) | 1 | 1.196× | 1.937× | 1.632× | 1.062× | 0.938× | 0.989× |

Use the parent environment and run `CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.check_situ_defer_banks /tmp/deferred0.json` and the same command on GPU 1 with a separate file and `--reverse`. GPU 0 records are split by shape because E128 initially received a five-buffer tuple on its separate gate launch. The corrected wrapper passes only the first three buffers to the forward-only pack. The E64 fused launch already did so. No failed measurements are included.
