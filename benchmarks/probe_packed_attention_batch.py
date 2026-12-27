"""Diagnostic only. Compare the 2x50 split with one 100-sequence attention call."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import _mxfp8_cute as mx
from rtx import _qk_mxfp8_attention as layouts

from .readme_bench import capture, compare, errors, summarize
from .train_packed_batch import tables


def probe(dest, grouped=False):
    torch.manual_seed(742)
    t = 51200
    x = torch.randn(t, 3072, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn(t, 1024, dtype=torch.bfloat16, device="cuda")
    w = torch.ones((2, 1, 64), device="cuda", requires_grad=True)
    g = torch.zeros((16, 1, 1), device="cuda", requires_grad=True)
    cu, sin, cos = tables(t)
    plan = tuple(mx.native_plan(64, True, hk=16, hq=16, bound=512, batch=25))

    def build(chunk):
        def run(x, w, g):
            if grouped and chunk == t:
                from rtx._mxfp8_cute_batch import grouped_qkv

                return grouped_qkv(
                    x.view(t, 48, 64), w, g, sin[: t // 2], cos[: t // 2], cu[:51], 512, 1e-5, plan
                ).flatten(1)
            pieces = []
            for v in x.split(chunk):
                pieces.append(
                    mx._apply(
                        *(p.view(chunk, 16, 64) for p in v.chunk(3, -1)),
                        cu[: chunk // 512 + 1],
                        512,
                        0,
                        False,
                        1e-5,
                        plan,
                        None,
                        0,
                        w,
                        g,
                        sin[:chunk],
                        cos[:chunk],
                    )
                )
            out = pieces[0] if chunk == t else torch.cat(pieces, dim=0)
            return out.flatten(1)

        compiled = torch.compile(run, fullgraph=True, dynamic=False)

        def fn():
            return compiled(x, w, g)

        return capture((fn, fn, (x, w, g)), dy)

    regular = layouts.supports_cute

    def eligible(*args):
        return (not grouped and args == (16, 16, 64, 100, 512, 51200)) or regular(*args)

    a, _av, aj, _ = build(t // 2)
    # Local shape experiment only. Do not widen the public dispatch contract.
    with patch.object(layouts, "supports_cute", eligible):
        b, _bv, bj, _ = build(t)
        checks = []
        for _ in range(3):
            with torch.no_grad():
                x.normal_()
                dy.normal_()
            for arm in (a, b):
                arm["joint"].replay()
            checks.append(errors(aj, bj))
        print("relative L2", checks, flush=True)
        assert max(map(max, checks)) < 0.005
        result = compare(
            a, b, {"plan": plan, "baseline": 50, "candidate": "joint_storage" if grouped else 100}
        )
        result.update(checks=checks, summary=summarize(result["groups_ms"]))
        dest.write_text(json.dumps(result))
        print(result["summary"])


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        probe(Path(sys.argv[1]), "--grouped" in sys.argv)
