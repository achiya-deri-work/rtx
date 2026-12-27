"""Isolate the 51,200-row E100 QB price iterations. No production dispatch changes."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import _routing_hard as hard
from rtx import routing

from .profile_transformer_stack import paired


def run(out):
    torch.manual_seed(742)
    n, e, k = 51200, 100, 4
    values = torch.randn((n, e), device="cuda").softmax(-1)

    def make(fused):
        def prices(v):
            p = torch.zeros(e, device=v.device)
            for _ in range(5):
                if fused:
                    nxt = torch.empty_like(p)
                    hard.fused_prices_into(v, p, v.new_empty((e, n)), nxt, k, 256)
                    p = nxt
                else:
                    cutoff = hard.warp_quantile(v - p[None, :], k, 256)
                    p = hard.quantile(v - cutoff[:, None], n * k // e, 256, True)
            return p

        f = torch.compile(prices, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        for _ in range(4):
            f(values)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            result = f(values)
        return g, result

    a, ya = make(False)

    def only_experiment(rows, experts):
        return (rows, experts) == (n, e)

    with (
        patch.object(hard, "_fused_columns", only_experiment),
        patch.object(routing, "_fused_columns", only_experiment),
    ):
        b, yb = make(True)
        for std in (0.0, 0.25, 1.0, 3.0):
            values.copy_((torch.randn_like(values) * std).softmax(-1))
            a.replay()
            b.replay()
            torch.testing.assert_close(ya, yb, atol=0, rtol=0)
        values.copy_(torch.randn_like(values).softmax(-1))

        def play(g):
            for _ in range(5):
                g.replay()

        res = paired(
            lambda: play(a), lambda: play(b), {"rows": n, "experts": e, "k": k, "rounds": 5, "replays": 5}
        )
        torch.testing.assert_close(ya, yb, atol=0, rtol=0)
        print(res["summary"])
        out.write_text(json.dumps(res))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]))
