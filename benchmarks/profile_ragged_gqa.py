"""Isolate row-scaled MXFP8 QK backward. Time device work on unchanged BF16 V and dO."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import rtx
from rtx._qk_mxfp8_attention import _backward_op, _buffers, _forward_op, _packed_backward_op
from .bench_rtx_fa4 import input_data
from .profile_transformer_stack import positions
from .review_training_paths import attention_case


def profile(nsys=False):
    case = attention_case("text")
    (q, k, v), dy, kw = input_data(case, 7319)
    sin, cos, cu, bound = positions(case.q_lengths, case.d)
    affine = torch.ones(2, 1, case.d, device="cuda")
    gain = torch.zeros(8, 1, 1, device="cuda")
    q, k = rtx.qknorm_rope_scale(q, k, affine, gain, sin, cos, output_format="mxfp8", tuning_policy=False)
    operands = (*_buffers(q, k), v)
    scale = case.d**-.5
    out, mx, inv = _forward_op(*operands, cu, cu, bound, bound, True, scale, True)
    delta = (out.float() * dy.float()).sum(-1)
    def run(tile):
        if tile == "packed":
            return _packed_backward_op(*operands, dy, out, mx, inv, cu, cu, bound, scale, bound)
        return _backward_op(*operands, dy, mx, inv, delta, cu, cu, bound, bound, True, scale, tile)
    report = dict(lengths=case.q_lengths, torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                  seed=7319, timings={})
    ref = run(0)
    for tile in (0, 3, 1, 2, "packed"):
        for _ in range(4):
            run(tile)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = run(tile)
        times = []
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(12):
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000)
        errors = [float((a.float()-b.float()).norm()/b.float().norm()) for a,b in zip(actual,ref,strict=True)]
        assert all(0 <= e < .005 for e in errors), errors
        if nsys:
            with torch.cuda.nvtx.range(f"backward-{tile}"):
                graph.replay()
                torch.cuda.synchronize()
            continue
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
        kernels = [(e.name, e.device_time_total) for e in prof.events()
                   if e.device_type == torch.autograd.DeviceType.CUDA]
        n = len(kernels)//3
        per_launch = [(name, statistics.mean(t for _,t in kernels[i::n])) for i,(name,_) in enumerate(kernels[:n])]
        print(tile, round(statistics.median(times), 1), [(k[:24],round(t,1)) for k,t in per_launch],errors,flush=True)
        report["timings"][str(tile)] = dict(samples_us=times, kernels_us=per_launch, relative_l2=errors)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        result = profile(args.nsys)
    if args.output:
        args.output.write_text(json.dumps(result, allow_nan=False))
