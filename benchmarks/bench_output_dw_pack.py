"""D512 backward sweep. Include packing, rounding and both products in each replay."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx.fp8_bwd import _launch_dx

from . import output_dw_pack as op
from . import train_output_window as source


def config():
    plan = json.loads(source.trial.packed.plan_bytes(512, "muon", overlap=True))["out"]
    _, b = source.train.mx_linear(plan["mx"], 8192, 512, 512)
    return source._intern_bwd_config(b)


def inputs():
    x, y, w = [
        torch.randn(m, 512, device="cuda", dtype=torch.bfloat16) * 0.02
        for m in (8192, 8192, 512)
    ]
    y[::32] = 0
    return y, x, w, torch.randint(2**61, (3,), device="cuda")


def reference(y, x, w, s, key, nv=False):
    qx, ax, q, a, fx, f, t, h, wt, wa = op.ind._axes(y, s, 1, [x, w], True)
    if nv:
        return op.direct._direct_products(
            [qx, wt, ax, wa, fx], [q, t, a, h, f], "plain", "64x64", False
        )
    dw = op.direct._gemm(q, t, a, h, f, "64x64")
    return _launch_dx(y, x, w, key), dw


def capture(fn):
    stream = torch.cuda.current_stream()
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn()
    return graph, outputs


def bench(shared=False):
    from . import output_shared_read as extra

    torch.manual_seed(325)
    y, x, w, s = inputs()
    key = config()

    def invoke(name):
        if name in ("nv", "mixed"):
            return reference(y, x, w, s, key, name == "nv")
        if name in extra.MODES:
            return extra.run(y, x, w, s[1:2].view(torch.int32), key, name)
        return op.columns(y, x, w, s, 1, key, name)

    modes = ("dx_first", *extra.MODES) if shared else op.MODES
    graphs = {
        name: capture(lambda name=name: invoke(name))
        for name in ("mixed", "nv", *modes)
    }
    for _ in range(2):
        for dst, src in zip((y, x, w, s), inputs(), strict=True):
            dst.copy_(src)
        for graph, _ in graphs.values():
            graph.replay()
        ref = reference(y, x, w, s, key)
        for name, (_, out) in graphs.items():
            if name != "nv":
                assert all(torch.equal(a, b) for a, b in zip(out, ref, strict=True)), (
                    name
                )

    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def sample(k):
        g = graphs[k][0]
        events[0].record()
        for _ in range(384):
            g.replay()
        events[1].record()
        events[1].synchronize()
        return events[0].elapsed_time(events[1]) * 1000 / 384

    groups = []
    for g in range(4):
        if g:
            time.sleep(4)
        keys = list(graphs)
        keys = keys[g:] + keys[:g]
        if g in (1, 2):
            keys.reverse()
        for k in keys:
            sample(k)
        samples = {k: [] for k in keys}
        for k in keys + keys[::-1] + keys[::-1] + keys:
            samples[k].append(sample(k))
        groups.append(samples)
        print(g, {k: round(median(v), 3) for k, v in samples.items()}, flush=True)
    return {
        "torch": torch.__version__,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "groups_us": groups,
        "replays": 384,
        "gap": 4,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--shared", action="store_true")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        results = bench(args.shared)
    with args.out.open("x") as f:
        json.dump(results, f, allow_nan=False)
