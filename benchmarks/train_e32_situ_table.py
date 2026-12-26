"""Live E32 comparison of SiTU derivative scheduling with fused rotary backward."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.kernels import situ_eden_adjoint as adj

from . import e32_axes, e32_residual
from .e32_situ_table import candidate


@contextmanager
def capture(key):
    from .compare_e32_saves import pack_rotary

    calls = {"shared": 0, "routed": 0}

    def make(corrected):
        def factory(side, width, **kw):
            assert side == "paired" and width == 32 and kw["vpl"] == 16 and kw["refine"]
            assert kw["rotation_size"] == 16 and kw["wide_loads"]
            routed = kw["route_dot"]
            assert kw["reuse_gate"] == routed and corrected
            assert kw["capacity"] == (1024 if routed else 8192)
            calls["routed" if routed else "shared"] += 1
            calls["evict_routed" if routed else "evict_shared"] = int(
                kw["stream_reads"]
            )
            if "keep" in key:
                kw["stream_reads"] = False
            return candidate(
                key.removeprefix("rotary+").removesuffix("+keep"),
                corrected,
                side,
                width,
                **kw,
            )

        return factory

    with (
        pack_rotary(1) as compiler,
        patch.object(adj, "Derivative", make(False)),
        patch.object(adj, "CorrectedDerivative", make(True)),
    ):
        yield calls
    assert calls["routed"] >= 6 and calls["shared"] >= 6
    assert compiler.counts["rotary"] == 6
    calls["rotary"] = 6


def run(i, reverse):
    original = e32_axes.projection_capture

    def select(key):
        return original(key) if key == "rotary" else capture(key)

    with patch.object(e32_axes, "projection_capture", select):
        return e32_residual.run(
            i,
            reverse,
            ["v4"],
            True,
            axes=["rotary", "rotary+split", "rotary+split+keep"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=[0, 1])
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh output")
    e32_residual.ov.study.job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        result = run(a.board, a.reverse)
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
