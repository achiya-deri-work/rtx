"""Trace warmed D512 SiTU graphs with identical input, upstream gradient and RNG."""

import argparse
import json
from pathlib import Path

import torch

from . import compare_d512_adjoint as bench

study = bench.study


def run(reference, selection, dest):
    ref, plans, hashes = study.frozen.load(
        reference, study.ROOT / "trials" / reference.stem
    )
    selected = json.loads(selection.read_text())
    if (
        ref["board"] != study.perf.job.board()
        or hashes != selected["identity"]["trials"]
    ):
        raise ValueError("Changed board or plans")
    m = ref["setup"]["batch"] * 512
    args, _, (dy,) = study.frozen.tuning.inputs("mx", "situ", m, 512, 1280, 873)
    oracle = study.float_reference("situ", args, dy)
    graphs = {}
    checks = {}
    for name in ("mx", "prior", "nv"):
        policy = None
        if name == "nv":
            if selected["gu_tile"]:
                plans["nv"]["situ"]["gu_dw_tile"] = selected["gu_tile"]
            policy = selected["policy"]
        g = bench.capture(ref, plans, "mx" if name == "mx" else "nv", args, dy, policy)
        graphs[name] = g
        torch.manual_seed(321)
        checks[name] = study.pair.screen(g, oracle)
    if not all(
        torch.equal(x, y)
        for x, y in zip(
            bench.replay(graphs["prior"]), bench.replay(graphs["nv"]), strict=True
        )
    ):
        raise ValueError("Changed outputs or gradients")
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for label, g in graphs.items():
            torch.manual_seed(991)
            for phase, graph in zip(("forward", "backward"), g[:2], strict=True):
                with torch.cuda.nvtx.range(label + "/" + phase):
                    graph.replay()
                    torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()
    with dest.open("x") as f:
        json.dump(
            {
                "selection": study.frozen.digest(selection),
                "tokens": m,
                "checks": checks,
                "source": study.frozen.digest(Path(__file__)),
            },
            f,
            indent=1,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    study.perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), study.perf.batch.mixed.experiment():
        run(a.reference, a.selection, a.dest)
