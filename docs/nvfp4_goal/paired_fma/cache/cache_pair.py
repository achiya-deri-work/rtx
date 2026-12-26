"""Standalone last-use comparison. See the adjacent README before running."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import situ_eden_adjointstream as st
import situ_scatter_dystream as ss
import torch

from benchmarks.compare_situ_paired_fma import (
    SiTUExpertSchedule,
    capture,
    dynamic,
    inputs,
    measure,
    speed,
    whichtest,
)
from rtx.kernels import situ_eden_adjoint as adj
from rtx.kernels import situ_scatter_dy as scat


def run(idx, rev):
    shape, _, _ = whichtest(idx)
    nv = SiTUExpertSchedule(
        **next(
            r["nv"]
            for r in json.loads(
                Path("docs/nvfp4_goal/joint_scatter/jreg0.json").read_text()
            )
            if r["shape"] == list(shape)
        )
    )
    nv = replace(nv, adjoint="paired_fma")
    print(shape, nv, flush=True)
    args, ids, inv, dy = inputs(shape)
    graphs = {}

    def layer(x, g, w, v):
        return dynamic("nv", nv, x, g, w, (ids, v, inv))

    impls = {"mx": (scat, adj), "nv": (ss, st)}
    for key in reversed(impls) if rev else impls:
        impl = impls[key]
        torch.compiler.reset()
        torch.manual_seed(321)
        with (
            patch.object(adj, "CorrectedDerivative", impl[1].CorrectedDerivative),
            patch.object(scat, "ScatterRow", impl[0].ScatterRow),
        ):
            graphs[key] = capture(layer, args, dy)
    for seed in (671, 672, 673):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        for key in impls:
            f, b, y, grads = graphs[key]
            torch.manual_seed(321)
            f.replay()
            b.replay()
            if key == "mx":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                for a, r in zip(
                    (y, *grads), (graphs["mx"][2], *graphs["mx"][3]), strict=True
                ):
                    assert torch.equal(a.view(torch.uint8), r.view(torch.uint8))
    pair = measure(graphs, ("mx", "nv"), 12)
    ratios, gain = speed(pair["groups"])
    print(idx, gain, flush=True)
    return dict(
        shape=shape,
        reverse=rev,
        baseline="paired_fma",
        candidate="paired_fma + L2 evict_first for dY, dZ and pre",
        ratios=ratios,
        speedup=gain,
        **pair,
    )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        out = []
        for i in sys.argv[3:]:
            out.append(run(int(i), int(sys.argv[1])))
            Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
