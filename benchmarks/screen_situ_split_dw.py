"""Screen down and gate/up weight gradients with their final reduction included."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from rtx.experimental_situ_eden import _SPLIT_DW, _pack, _product

from .compare_nvfp4_packed_gemm import native_scales


def screen(m, n, k):
    torch.manual_seed(591)

    def operand(rows):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        q, s, f = _pack(x, torch.ones(rows, device=x.device))
        return q, native_scales(s).view_as(s), f

    a, b = operand(m), operand(n)
    args = a[0], b[0], a[1], b[1], torch.cat((a[2], b[2])), []
    graphs = {}
    study = {}
    for mode in ("64x64", "64x128", "plain", *_SPLIT_DW):
        start = monotonic()
        graph = torch.cuda.CUDAGraph()
        _product(*args, mode, 16)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = _product(*args, mode, 16)[0]
        graph.replay()
        if not graphs:
            ref = out.clone().float()
        err = ((out.float() - ref).norm() / ref.norm()).item()
        assert err < 0.005, (mode, err)
        study[mode] = {"relative": err, "ms": [], "setup": monotonic() - start}
        graphs[mode] = (graph, out)
    keys = list(graphs)
    for i in range(9):
        order = keys[i:] + keys[:i]
        if i % 2:
            order.reverse()
        for name in order:
            graph, _ = graphs[name]
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            graph.replay()
            events[0].record()
            for _ in range(24):
                graph.replay()
            events[1].record()
            events[1].synchronize()
            if i:
                study[name]["ms"].append(events[0].elapsed_time(events[1]) / 24)
    times = {p: median(v["ms"]) for p, v in study.items()}
    best = min(times, key=times.get)
    print(
        m,
        n,
        k,
        "control",
        round(times["64x64"] * 1000, 2),
        "best",
        best,
        round(times[best] * 1000, 2),
        "gain",
        round(times["64x64"] / times[best], 3),
        flush=True,
    )
    return {"shape": [m, n, k], "trials": study, "winner": best}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(512, 768))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    assert not a.out.exists()
    data = {
        "width": a.width,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for k in (32768, 8192, 16384):
            for m, n in ((a.width, 512), (1024, a.width)):
                data["rows"].append(screen(m, n, k))
                a.out.write_text(json.dumps(data, allow_nan=False) + "\n")
