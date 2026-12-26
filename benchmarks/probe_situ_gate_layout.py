"""Defer only the gate bank transpose while retaining a dynamic down-first scan."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from cutlass import Int32, cute

from rtx import experimental_situ_moe as moe
from rtx.experimental_situ_eden import _SiTU
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import Peaks
from rtx.kernels.situ_overlap import BlockMaxOverlap
from rtx.kernels.situ_square_weights import ForwardSquareWeights, StreamingSquareWeights

from .compare_situ_mx import inputs, measure, oracle, screen, speed
from .probe_situ_deferred import transpose
from .profile_situ_large_banks import layer_graph, registered


@dataclass(frozen=True)
class StreamForward(ForwardSquareWeights):
    stream_input = True


@dataclass(frozen=True)
class GateOnly(BlockMaxOverlap):
    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        g, d, r, f, p = args[:5]
        self.scan(x, g, d, r, p).launch(
            grid=(self.first_count // 4, 1, 1), block=(128, 1, 1), stream=stream
        )
        self.finish(p, f, True).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)
        self.overlap(x, args).launch(
            grid=(self.mixed + self.packs, 1, 1), block=(512, 1, 1), stream=stream
        )
        self.gate.kernel(g, args[5:8]).launch(
            grid=(self.second_count * self.chunk // (self.gate.height * 64), 1, 1),
            block=(self.gate.height * 8, 1, 1),
            stream=stream,
        )


@torch.library.custom_op("rtx_study::gate_defer", mutates_args=(), device_types="cuda")
def pack(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    panel: int,
    height: int,
    compiled: bool,
) -> list[torch.Tensor]:
    n, d = x.shape
    e = g.shape[0]
    assert height in (16, 32, 64) and d % 256 == 0 and n % 128 == 0
    assert g.shape == (e, 256, d) and w.shape == (e, d, 128)
    assert all(
        t.dtype == torch.bfloat16
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        and t.device == x.device
        for t in (x, g, w)
    )
    out = fake(x, g, w, panel, height, compiled)
    r, f, gq, gs, *down = out
    op = GateOnly(
        StreamForward(256, d, True, True, 0, height),
        StreamingSquareWeights(d, 128, False, True, panel),
        Peaks(d, 128, e * d, 0.5, compiled, True, e, False),
        n,
        False,
        True,
        2048,
    )
    p = f.new_empty(op.first_count)
    launch(op, n, d, x, g, w, r, f, p, f[1:2], gq, gs, gq, gs, f[3:], *down)
    return out


@pack.register_fake
def fake(x, g, w, panel, height, compiled):
    out = moe._overlap_square_fake(x, g, w, 0, panel, False, True, 2048, compiled)
    return out[:4] + out[6:10]


def deferred(
    x,
    g,
    w,
    dx,
    panel,
    first,
    late,
    chunk,
    compiled,
    fixed,
    block_max,
    stream_input,
    inverse,
    *,
    height,
):
    assert (
        not dx
        and not first
        and late
        and chunk == 2048
        and not fixed
        and block_max
        and stream_input
        and inverse is None
    )
    r, f, gq, gs, *down = pack(x, g, w, panel, height, compiled)
    return [r, f, gq, gs, gq, gs, *down]


class GateGrad(torch.autograd.Function):
    forward = staticmethod(_SiTU.forward)

    @staticmethod
    def backward(ctx, dy):
        return _SiTU.backward(Partners(ctx, dy), dy)


class Partners:
    def __init__(self, ctx, dy):
        self.dx_panel = ctx.dx_panel
        self.experts = ctx.experts
        self.grouped = ctx.grouped
        self.hidden = ctx.hidden
        self.joint_peaks = ctx.joint_peaks
        self.needs_input_grad = ctx.needs_input_grad
        self.plan = ctx.plan
        self.reverse_x = ctx.reverse_x
        saved = list(ctx.saved_tensors)
        saved[5], saved[6] = transpose(saved[5], saved[6], self.experts, True, 0, dy)
        self.saved_tensors = tuple(saved)


@contextmanager
def policy(height):
    if not height:
        yield
        return
    with (
        patch.object(moe, "_overlap_square", partial(deferred, height=height)),
        patch.object(moe, "_SiTU", GateGrad),
    ):
        yield


def run(idx, heights, pair, reverse):
    shape, base, mx = registered(idx)
    data = inputs(shape)
    args, _ids, _inv, dy = data
    ref = oracle(*data)
    graphs = {}
    plan = replace(base, overlap_scan="down_stream", joint_scatter=False)
    cases = {
        "base": (base, 0),
        **{f"gate{h}": (plan, h) for h in heights},
        "mx": (mx, 0),
    }
    checks = {}
    for key in reversed(cases) if reverse else cases:
        cfg, h = cases[key]
        with policy(h):
            graphs[key] = layer_graph(cfg, data, mx=key == "mx")
        checks[key] = []
        torch.manual_seed(321)
        checks[key].append(screen(graphs[key], ref))
        print(idx, key, checks[key][0][0], flush=True)
    for key in reversed(graphs):
        torch.manual_seed(321)
        checks[key].append(screen(graphs[key], ref))
        print(idx, key, checks[key][-1][0], flush=True)
    for seed in (655, 656, 657):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
            if seed == 656:
                args[1][:, ::7].zero_()
                dy[::5].zero_()
        for key in cases:
            if key == "mx":
                continue
            torch.manual_seed(seed)
            f, b, y, grads = graphs[key]
            f.replay()
            b.replay()
            actual = (y, *grads, torch.cuda.get_rng_state())
            if key == "base":
                reference = actual
            else:
                for a, r in zip(actual, reference, strict=True):
                    if not torch.equal(a.view(torch.uint8), r.view(torch.uint8)):
                        raise ValueError((idx, key, seed))
    result = {
        "shape": shape,
        "base": asdict(base),
        "plan": asdict(plan),
        "mx": mx.to_dict(),
        "checks": checks,
    }
    if pair:
        assert len(heights) == 1
        for key in ("mx", "base") if reverse else ("base", "mx"):
            timing = measure(
                {"nv": graphs[f"gate{heights[0]}"], "mx": graphs[key]},
                ("nv", "mx") if reverse else ("mx", "nv"),
                12,
            )
            ratios, gain = speed(timing["groups"])
            result[key + "_times"] = {**timing, "ratios": ratios, "speedup": gain}
            print(idx, key, gain, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("idx", type=int, choices=[3, 6])
    p.add_argument("--heights", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--pair", action="store_true")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(a.idx, a.heights, a.pair, a.reverse)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
