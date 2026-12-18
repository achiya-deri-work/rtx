"""Replay one Q branch of the packed encoder backward, with fixed D64 schedules."""
import argparse
import json
from statistics import median

import torch
from rtx.kernels.qk_prologue import forward, backward, gain_backward


def branch(tokens, width):
    x = torch.randn((tokens, 8, width), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    theta = torch.randn((tokens, width//2), device="cuda")
    s, c = theta.sin(), theta.cos()
    a = (1 + .05 * torch.randn(width, device="cuda")).expand(8, -1)
    gain = torch.randn(8, device="cuda") * .03
    p, sc, r, codes = forward(x, a, s, c, 1e-5, True, 8, 4, log_gain=gain, refined=True)

    def run(mode):
        dx, dw, _, _ = backward(dy, a, s, c, r, x if mode == "input" else None, p, sc,
                                log_gain=gain, residual=codes if mode == "residual" else None)
        return dx, *gain_backward(dw, a, gain, True, True)

    return run


def main(args):
    torch.manual_seed(843)
    modes = ("input", "output", "residual")
    runs = [branch(args.tokens, args.width) for _ in range(args.layers)]
    graphs = {}
    for state in modes:
        for _ in range(4):
            values = runs[0](state)
        assert all(torch.isfinite(t).all() for t in values)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = [run(state) for run in runs]
        graph.replay()
        for x, y in zip(values, outputs[0]):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        graphs[state] = graph
    torch.cuda.synchronize()
    if args.profile:
        torch.cuda.cudart().cudaProfilerStart()
        for mode in modes:
            with torch.cuda.nvtx.range(mode):
                graphs[mode].replay()
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    times = {k: [] for k in modes}
    for i in range(16):
        for mode in (modes if i%2 == 0 else modes[::-1]):
            g = graphs[mode]
            g.replay()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(10):
                g.replay()
            b.record()
            b.synchronize()
            times[mode].append(a.elapsed_time(b)*1000/(10*len(runs)))
    print(json.dumps(dict(median_us={k: median(t) for k, t in times.items()}, samples_us=times,
                          device=torch.cuda.get_device_name(), torch=str(torch.__version__), **vars(args))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=18)
    with torch.cuda.stream(torch.cuda.Stream()):
        main(p.parse_args())
