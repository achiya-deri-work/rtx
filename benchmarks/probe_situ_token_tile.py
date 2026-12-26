"""Probe the transposed dY transform against the 128-slot reference."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_moe import _token_dw, _token_dw_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_token_tile import TokenTile

from .compare_situ_mx import cases


def probe(idx, large=False):
    if large:
        from .report_situ_h128_dx import ROOT, load

        ref = load(ROOT / f"hdxcast{idx}.json")
        assert str(torch.cuda.get_device_properties(0).uuid) == ref["device"]
        e, c, k, d, h = ref["bank"]
    else:
        e, c, k, d, h = cases("moe")[idx][0]
    m = e * c
    n = m // k
    torch.manual_seed(962)
    g = torch.empty((n, d), device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros(m, device="cuda", dtype=torch.int32)
    s = torch.rand(128, device="cuda")

    def baseline():
        return _token_dw(g, ids, s, e, 32, 16, 16)

    graphs = {}
    out = _token_dw_fake(g, ids, s, e, 32, 16, 16)
    plans = [
        TokenTile(d, c, a, b, p, w)
        for a, b in ((32, 128), (64, 256), (64, 128))
        for p in (False, True)
        for w in (True, False)
    ]
    if large:
        plans = [
            TokenTile(d, c, a, b, stripe=width)
            for a, b in ((64, 256), (64, 128), (32, 128))
            for width in (0, 64, 128, 256)
        ]
    for op in [None, *plans]:

        def run(op=op):
            if op is None:
                return baseline()
            launch(op, m, d, g, s, *out, ids)
            return out

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = run()
        if op is None:
            ref = result
        key = (
            f"{op.cols}x{op.threads}_packed{int(op.packed)}_wide{int(op.wide)}"
            if op
            else "base"
        )
        if large and op:
            key += f"_stripe{op.stripe}"
        graphs[key] = graph
    for i, std in enumerate((0, 1e-27, 1e12, 0.01)):
        g.normal_(std=std)
        s.uniform_()
        g[::16, ::8] = 0
        ids.copy_(torch.cat([torch.randperm(n, device="cuda") for _ in range(k)]))
        if i in (1, 2):
            ids[::16] = -1
            ids[1::16] = n
        for key, graph in graphs.items():
            for t in out:
                t.view(torch.uint8).fill_(165)
            graph.replay()
            if key != "base":
                for a, b in zip(out, ref, strict=True):
                    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                        raise ValueError((idx, key, i, (a != b).sum().item()))
    rng = random.Random(611)
    events = []
    samples = {key: [] for key in graphs}
    for i in range(14):
        for key in rng.sample(list(graphs), len(graphs)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(24):
                graphs[key].replay()
            b.record()
            if i >= 2:
                events.append((key, a, b))
    torch.cuda.synchronize()
    for key, a, b in events:
        samples[key].append(a.elapsed_time(b) * 1000 / 24)
    best = sorted((round(median(t), 3), k) for k, t in samples.items())
    print(idx, median(samples["base"]), best[:3], flush=True)
    return {"shape": [e, c, k, d, h], "samples_us": samples}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--large", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for i in a.indices:
            rows.append(probe(i, a.large))
            a.out.write_text(json.dumps(rows, indent=1) + "\n")
