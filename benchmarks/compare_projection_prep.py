"""Paired CUDA graph comparisons using the five-model panel's shapes and routes."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx import _moe_execution as execution
from rtx import _nvfp4_moe as nv
from rtx.kernels.qk_mxfp8_output import output_linear
from rtx.kernels.qk_mxfp8_projection import dgrad_zero_dq, packed_output_dw_dgrad

from .model_autotune import MODELS


def capture(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = fn()
    graph.replay()
    return graph, outputs


def measure(graph):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(3):
        graph.replay()
    start.record()
    for _ in range(16):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 16


def paired(a, b):
    groups = []
    for i, order in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        if i:
            time.sleep(4)
        pair = {"A": [], "B": []}
        for key in order:
            pair[key].append(measure(a if key == "A" else b))
        groups.append(pair)
    ratios = [median(p["A"]) / median(p["B"]) for p in groups]
    return {"groups_us": groups, "ratios": ratios, "speedup": median(ratios)}


def bf(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def projection(spec):
    t, d, h = spec.tokens, spec.width, spec.heads
    dy, w = bf(t, d), bf(d, d) / 32
    out = (
        (torch.randn((t, h, d // h), device="cuda") * 20)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    codes = torch.randint(
        119, 127, (t, h, d // h // 32), device="cuda", dtype=torch.uint8
    )
    # One sequence isolates the projection. The full model uses the original offsets.
    cu = torch.tensor([0, t], device="cuda", dtype=torch.int32)
    dense = (
        out.view(torch.float8_e4m3fn).float()
        * torch.exp2(codes.float() - 127).repeat_interleave(32, -1)
    ).view(t, d)
    a, baseline = capture(
        lambda: (
            output_linear(out, codes, None, dy, True),
            *dgrad_zero_dq(dy, w, out, cu, t, True, codes),
        )
    )
    b, candidate = capture(lambda: packed_output_dw_dgrad(dy, w, out, codes, cu, t))
    errors = []
    for i in range(2):
        if i:
            dy.normal_()
            a.replay()
            b.replay()
        ref = dy.float().T @ dense
        for before, after in zip(baseline[1:], candidate[1:], strict=True):
            assert torch.equal(before.view(torch.uint8), after.view(torch.uint8))
        assert torch.count_nonzero(candidate[-1]) == 0
        err = [
            ((r[0].float() - ref).norm() / ref.norm()).item()
            for r in (baseline, candidate)
        ]
        assert max(err) < 0.002, err
        errors.append(err)
    return dict(relative_l2=errors, **paired(a, b))


def expert_arm(shape, args, suffix):
    key, types, sizes, views, outputs = execution.layout(
        shape, nv._config(shape[4]), "nvfp4_backward" + suffix
    )
    buffers = execution.allocate(args[0], types, sizes, views)
    launch = execution.compiled_plan(key, args[0].device.index)

    def run():
        launch(args, buffers)
        return tuple(buffers[i] for i in outputs)

    # Capture references raw arena addresses. Hold all views through the last replay.
    return *capture(run), buffers


def experts(spec, route):
    torch.manual_seed(93)
    ids, w, inv = torch.load(route, map_location="cuda", weights_only=True)
    e, c = ids.shape
    n, k = inv.shape
    d, h = spec.width, spec.hidden
    assert (e, c, n, k) == (spec.experts, spec.capacity, spec.tokens, spec.top_k)
    args = [
        bf(n, d),
        bf(e * 2 * h, d),
        bf(e * d, h),
        ids,
        w,
        inv,
        bf(n, d).float(),
        bf(e * c, 2 * h),
        bf(e * c, h),
        bf(e * c, d),
    ]
    shape = (n, d, e, c, k, h)
    assert nv._panel_schedule(*shape)
    a, baseline, _old = expert_arm(
        shape, args, "_striped" if nv._striped_backward(*shape) else ""
    )
    b, candidate, _new = expert_arm(shape, args, "_panels")
    for i in range(2):
        if i:
            args[6].normal_()
            a.replay()
            b.replay()
        for x, y in zip(baseline, candidate, strict=True):
            assert x.isfinite().all() and torch.equal(x, y)
    return dict(equal_gradients=len(baseline), **paired(a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("experts", "projection"))
    parser.add_argument(
        "directory", type=Path, help="Profile root containing per-model routes.pt"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(9)
    assert torch.cuda.get_device_capability() == (12, 0)
    results = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in ("dense512", "moe512", "dense1024", "moe768", "moe1b"):
            spec = MODELS[name]
            if args.operation == "projection":
                result = projection(spec)
            elif spec.experts:
                result = experts(spec, args.directory / name / "routes.pt")
            else:
                continue
            results[name] = result
            print(name, result["ratios"], flush=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
