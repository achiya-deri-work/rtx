"""Check the E32 derivative layout and exact E2M1 decoding in compiled training."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import cute
from torch._inductor import config

from rtx.kernels import situ_eden_adjoint as adj
from rtx.kernels.situ_eden import Codec

from . import compare_situ_compact_banks as study
from . import situ_partner_rng as rng
from .probe_situ_early_x import screen
from .probe_situ_scale_pair import Pair


@dataclass(frozen=True)
class Derivative(adj.CorrectedDerivative):
    unroll_dw: bool = True
    ptx_pairs: bool = False
    bf: bool = False
    decode = Pair.decode
    native = Codec._decode_native_pair

    @cute.jit
    def _decode_native_pair(self, packed):
        if cutlass.const_expr(self.bf):
            a, b = self.decode(packed)
        else:
            a, b = self.native(packed)
        return a, b


class BfPartner(rng.Partner):
    _decode_native_pair = Pair.decode


class PairedPartner(rng.Partner):
    ptx_pairs = True


class BothPartner(BfPartner):
    ptx_pairs = True


@contextmanager
def variant(name):
    rows, unroll, pairs, bf, partner = map(int, name.split("_"))

    def factory(side, width, **kw):
        assert (side, width, kw["threads"], kw["capacity"]) == ("paired", 32, 256, 1024)
        kw["threads"] = rows * 8
        return Derivative(
            side, rows, **kw, unroll_dw=bool(unroll), ptx_pairs=bool(pairs), bf=bool(bf)
        )

    cls = (rng.Partner, BfPartner, PairedPartner, BothPartner)[partner]
    with (
        patch.object(adj, "CorrectedDerivative", factory),
        patch.object(rng, "join", partial(rng.join, rounder=cls)),
    ):
        yield


def probe():
    shape, nv, _, _ = study.job.moe.config(0)
    args, ids, inv, dy = study.pair.inputs(shape)
    nv = replace(nv, dy_tile="64x64x128_parallel")

    def layer(x, g, w, v):
        return study.job.moe.dynamic("nv", nv, x, g, w, (ids, v, inv))

    torch.compiler.reset()
    torch.manual_seed(321)
    rewrite = rng.TrainingSeeds(("routed",), share_gradient=False)
    arms = {}
    with config.patch(
        post_grad_custom_pre_pass=rewrite, fx_graph_cache=False, fallback_random=False
    ):
        fn = torch.compile(
            layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

        def capture():
            for _ in range(2):
                torch.autograd.grad(fn(*args), args, dy)
            assert rewrite.counts["routed"] == 1
            f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            stream = torch.cuda.current_stream()
            with torch.cuda.graph(f, stream=stream):
                y = fn(*args)
            with torch.cuda.graph(b, stream=stream):
                grad = torch.autograd.grad(y, args, dy)
            return f, b, y, grad

        arms["prior"] = capture()
        variants = [
            f"{r}_{u}_{p}_{b}_0"
            for r in (32, 16)
            for u in (1, 0)
            for p in (0, 1)
            for b in (0, 1)
        ]
        variants.extend(f"32_1_0_0_{i}" for i in (1, 2, 3))
        for key in variants:
            with variant(key):
                graph = capture()
            study.job.exact({"prior": arms["prior"], "nv": graph}, args, dy)
            print("exact", key)
            arms[key] = graph
    with torch.no_grad():
        torch.manual_seed(825)
        args[0].normal_()
        dy.normal_()
    times = screen(arms)
    study.change(shape, ids, inv, args, dy)
    for graph in list(arms.values())[1:]:
        study.job.exact({"prior": arms["prior"], "nv": graph}, args, dy)
    return {
        "board": study.job.perf.job.board(),
        "shape": shape,
        "times_us": times,
        "exact": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    a = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        report = probe()
        with a.path.open("x") as f:
            json.dump(report, f, allow_nan=False)
