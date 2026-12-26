# Direct packing for unaligned frozen H128 pools

The new frozen plan reads only live BF16 rows, computes their equalizers and fuses the final maximum reduction with packing. It pads the packed MMA tiles with zeros and uses one warp per gate block. It can also supply one input pack to routed and shared experts. The tuner considers it for 1–48 slots, D up to 1,024, top-k up to eight and at most 512 tokens when the row count is not a multiple of 128. Aligned pools keep their previous choices and tuning keys.

Each entry gives GPU 0 / GPU 1 on the HOME 5090s. The candidate was timed even if it lost selection. All measurements cover the routed layer with supplied assignments and prepacked weights. These are synthetic prefill shapes. The [earlier trained E128 results](../README.md) cover aligned inputs.

| E, D, k | Tokens | Slots | Direct vs best prior NVFP4 | Direct vs packed MXFP8 | Selected on both |
|---|---:|---:|---:|---:|---|
| 36, 768, 6 | 192 | 32 | 1.195 / 1.114× | 1.109 / 1.018× | Yes |
| 36, 768, 6 | 96 | 16 | 1.360 / 1.250× | 1.106 / 1.083× | Yes |
| 32, 512, 4 | 192 | 24 | 1.143 / 1.146× | 1.001 / 1.000× | Yes |
| 64, 1024, 8 | 320 | 40 | 0.934 / 0.929× | 1.000 / 1.004× | No |
| 128, 768, 4 | 224 | 7 | 1.095 / 1.198× | 1.275 / 1.397× | Yes |

The [driver](../../../../benchmarks/compare_situ_stripes.py) searched all eligible NVFP4 plans and checked journal reuse. It then compared compiled CUDA Graphs with the fastest prior NVFP4 plan and the faster of two MXFP8 candidates from a separate screen. Both cards kept an older plan on E64. For each shape all NVFP4 outputs matched TMA exactly on three changed activation and route-weight draws. Errors against an FP32 reference are in [GPU 0](direct0.json) and [GPU 1](direct1.json).

Each group used four 32-replay observations per arm. The four orders were ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps. GPU 1 reversed graph order and labels. Speedups are medians of group median control/candidate time ratios. Preliminary screens covered [CTA geometry 0](screen0.json), [geometry 1](screen1.json), [input packing 0](fuse0.json) and [packing 1](fuse1.json).

Run on Torch 2.15.0+cu132 and CuTe DSL 4.9 with this checkout on PYTHONPATH.

```bash
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 python -P -m benchmarks.compare_situ_stripes "$out/direct0.json" --direct
CUDA_VISIBLE_DEVICES=1 python -P -m benchmarks.compare_situ_stripes "$out/direct1.json" --direct --reverse
python -P -m pytest -q tests/test_situ_short_bank.py
```
