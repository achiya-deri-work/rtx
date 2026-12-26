"""Recheck H128 operand tiles at the actual 32K pool sizes with both panels."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .profile_situ_h128_batch import (
    SiTUExpertSchedule,
    load,
    pair,
    published_situ_experts,
    settings,
    summaries,
)
from .report_situ_h128_dx import ROOT, verify


def variants(base):
    other = {"64x32x128": "64x64x256", "64x64x256": "64x32x128"}
    yield base
    for field in ("dx_k128", "dw_k128", "reverse_x"):
        yield replace(base, **{field: not getattr(base, field)})
    yield replace(base, dx_k128=False, dw_k128=False)
    yield replace(base, x_tile=other[base.x_tile])
    yield replace(base, z_tile=other[base.z_tile])
    yield replace(base, adjoint="paired_fma")


def trial(plan, args, ids, inv, dy, peaks, ref, anchor):
    def fn(x, g, w, v):
        return published_situ_experts(
            x,
            g,
            w,
            (ids, v, inv),
            peaks,
            schedule=plan,
            reverse=ids.shape[0] == 128,
            graph_cast=True,
        )

    torch.compiler.reset()
    torch.manual_seed(321)
    graph = pair.capture(fn, args, dy)
    torch.manual_seed(321)
    ms, scores = pair.screen(graph, ref)
    if anchor is not None:
        for seed in (711, 712):
            for g in (anchor, graph):
                torch.manual_seed(seed)
                g[0].replay()
                g[1].replay()
                if g is anchor:
                    rng = torch.cuda.get_rng_state()
            assert torch.equal(rng, torch.cuda.get_rng_state())
            torch.testing.assert_close(anchor[2:], graph[2:], atol=0, rtol=0)
    return graph, {"config": asdict(plan), "ms": ms, "checks": scores}


def screen(e):
    source = load(ROOT / f"hdxcast{e}.json")
    verify(
        source,
        load(ROOT.parent / "prenorm" / f"hpr{e}head.json"),
        load(ROOT / f"hdx{e}.json"),
        cast=True,
    )
    assert str(torch.cuda.get_device_properties(0).uuid) == source["device"]
    assert str(torch.__version__) == source["torch"]
    base = SiTUExpertSchedule(**source["nv"])
    data = pair.inputs(source["bank"])
    peaks = summaries(data[0][1:3])
    ref = pair.oracle(*data)
    anchor = winner = None
    best = 0
    rows = []
    for plan in variants(base):
        graph, r = trial(plan, *data, peaks, ref, anchor)
        if anchor is None:
            anchor = graph
        if not rows or r["ms"][2] < rows[best]["ms"][2]:
            winner = graph
            best = len(rows)
        print(len(rows), r["ms"], flush=True)
        rows.append(r)
    result = {k: source[k] for k in ("device", "torch", "bank", "nv")}
    if best:
        labels = ("base", "candidate") if e == 128 else ("candidate", "base")
        result.update(pair.measure({"base": anchor, "candidate": winner}, labels, 12))
        print(result["ms"])
    return dict(result, trials=rows, best=best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experts", type=int, choices=(64, 128))
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Use a fresh output")
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = screen(a.experts)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")
