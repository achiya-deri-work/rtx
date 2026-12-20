"""Frozen expert route-gradient fusion check and replay timing."""

import json
import sys
from pathlib import Path

import torch

from benchmarks.profile_sparse_moe import compiled, measure
from rtx._nvfp4_moe import prepared
from rtx.routing import BalancedRouting


def main(path, out):
    x, gu, down, ids, w, inv, dy = torch.load(
        path, map_location="cuda", weights_only=True
    )
    inputs = (x, gu, down, w)
    for t in inputs:
        t.requires_grad_()

    def run(x, gu, down, w, dot):
        return prepared(x, gu, down, BalancedRouting(ids, w, inv), route_dot=dot)

    f = compiled(run)

    def train(dot):
        y = f(*inputs, dot)
        return (y, *torch.autograd.grad(y, inputs, dy))

    arms = []
    for dot in (False, True):
        for _ in range(3):
            train(dot)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            data = train(dot)
        g.replay()
        arms.append((g, data))
    diffs = []
    for i, (a, b) in enumerate(zip(arms[0][1], arms[1][1], strict=True)):
        if i != 4:
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        diffs.append(
            float(
                (a.detach().float() - b.detach().float()).norm()
                / a.detach().float().norm()
            )
        )
    print("relative", diffs)
    assert diffs[-1] < 2e-6
    report = measure(
        arms[0][0].replay,
        arms[1][0].replay,
        metadata={"scope": "expert", "candidate": "route_dot"},
        repeats=12,
    )
    report["relative"] = diffs
    print(report["summary"])
    Path(out).write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main(*sys.argv[1:])
