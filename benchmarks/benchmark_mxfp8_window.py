"""Warm CUDA graph timings for packed local attention, including all operand packing.

Run with CUDA_VISIBLE_DEVICES=0 python -m benchmarks.benchmark_mxfp8_window
"""
import argparse
from itertools import accumulate
from statistics import median

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.varlen import varlen_attn

import rtx


def _capture(fn):
    for _ in range(2):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()
    graph.replay()
    # A backward graph borrows the captured forward's saved tensors.
    return graph, result


def _time(captures, repeats):
    times = {name: [] for name in captures}
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(8):
        for name in (reversed(captures) if i % 2 else captures):
            graph = captures[name][0]
            graph.replay()
            start.record()
            for _ in range(repeats):
                graph.replay()
            stop.record()
            stop.synchronize()
            times[name].append(start.elapsed_time(stop) * 1000 / repeats)
    return {name: median(rows) for name, rows in times.items()}


def measure(d, hk, window, lengths, repeats):
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    bound = max(lengths)
    inputs = tuple(torch.randn(sum(lengths), h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                   for h in (8, hk, hk))
    dy = torch.randn_like(inputs[0])
    kw = dict(cu_seqlens_q=cu, max_seqlen_q=bound, cu_seqlens_k=cu, max_seqlen_k=bound)

    @torch.no_grad()
    def inference():
        return rtx.flash_attention(*inputs, window_size=window, inference_precision="mxfp8", **kw)

    def train():
        return rtx.mxfp8_flash_attention(*inputs, window_size=window, **kw)

    def full():
        return rtx.mxfp8_flash_attention(*inputs, causal=window[1] == 0, **kw)

    def native():
        return varlen_attn(*inputs, cu, cu, bound, bound, window_size=window, enable_gqa=hk < 8)

    captures = {"infer": _capture(inference)}
    for name, fn in (("mx", train), ("full", full), ("torch", native)):
        captures[name] = _capture(fn)
        out = captures[name][1]
        captures[name + "_b"] = _capture(lambda y=out: torch.autograd.grad(y, inputs, dy, retain_graph=True))
    ref = captures["torch"][1].float()
    for name in ("mx", "infer"):
        err = (captures[name][1].float() - ref).norm() / ref.norm()
        if not err < .09:
            raise RuntimeError(f"{name} disagrees with local Flash by {float(err):.3%}")
    us = _time(captures, repeats)
    step = us["mx"] + us["mx_b"]
    for key in ("torch", "full"):
        us[key + "_over_mx"] = (us[key] + us[key + "_b"]) / step
    print(d, hk, window, lengths, {k: round(v, 2) for k, v in us.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.manual_seed(713)
    print(torch.cuda.get_device_name(), torch.__version__, "median microseconds, ratios for F+B")
    with torch.cuda.stream(torch.cuda.Stream()), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for d, hk, window in [(64, 8, (128, 128)), (64, 8, (512, 512)), (64, 2, (255, 0)),
                              (128, 8, (512, 512)), (128, 2, (511, 0))]:
            measure(d, hk, window, [4096] * 4, args.repeats)
        measure(64, 8, (128, 128), [513, 1021, 2048, 4095] * 2, args.repeats)
        measure(128, 2, (511, 0), [8192, 4096, 3072, 1024], args.repeats)


if __name__ == "__main__":
    main()
