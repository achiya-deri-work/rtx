"""Vary SM120 grouped K128 stores for expert panels and dX."""

import argparse
import json
import random
from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.configs.nvfp4 import NVFP4GemmConfig, NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.fp4 import _packed_fp4_view
from rtx.kernels import nvfp4_gemm, pingpong

from .probe_situ_bank_table import whichtest
from .probe_situ_static_finish import run

PLANS = {
    **{
        f"{epi}_{warps}w": (epi, warps)
        for epi in ("tma", "direct")
        for warps in (4, 8, 16)
    },
    "triple": (2, 64, 6, 1, True),
    "deep": (3, 32, 8, 1, True),
    "free": (4, 32, 4, 1, True),
    "wide": (4, 64, 2, 1, True),
    "double": (3, 64, 4, 1, True),
    "short": (2, 64, 4, 1, True),
    "full": (3, 128, 2, 1, True),
    "small": (2, 128, 2, 1, True),
    "together": (3, 64, 4, 2, False),
    "drain": (3, 64, 4, 1, False),
}


@contextmanager
def variant(label, dx=False):
    orig = nvfp4_gemm.compile_nvfp4_grouped_gemm

    @lru_cache(maxsize=24)
    def compile_fn(problem, config, *, experts, outer_factor_mode, **kwargs):
        if kwargs.get("wide_panel") is False:
            kwargs.pop("wide_panel")
        if problem.k != 128 or (outer_factor_mode != "pair" and not dx) or kwargs:
            return orig(
                problem,
                config,
                experts=experts,
                outer_factor_mode=outer_factor_mode,
                **kwargs,
            )
        if len(PLANS[label]) == 2:
            epi, warps = PLANS[label]
            cfg = NVFP4GemmConfig(
                tile_k=128,
                stages=1,
                atom_layout_m=warps // 2,
                scale_role="tma",
                scale_layout="mma128",
                a_swizzle="64b",
                b_swizzle="64b",
                grid_swizzle=1,
                epilogue=epi,
                store_vec=4 if epi == "tma" else 1,
            )
            error = cfg.rejection(problem)
            if error:
                raise ValueError(error)
            gemm = nvfp4_gemm.NVFP4GemmKernel

            def uniform(*args, **kwargs):
                op = gemm(*args, **kwargs)
                op.batch_count = experts
                op.batch_output_shape = (problem.m, problem.n)
                return op

            with patch.object(nvfp4_gemm, "NVFP4GemmKernel", uniform):
                return nvfp4_gemm._compile_nvfp4_gemm(
                    problem, cfg, outer_factor_mode, experts, None, False
                )
        ab, size, stages, order, defer = PLANS[label]
        klass = pingpong.PingPongGemm

        def factory(*args, **kw):
            op = klass(*args, **kw)
            op.epi_tile = (64, size)
            op.epi_stage = stages
            op.order_depth = order
            op.defer_store_tail = defer
            op.ab_stage = ab
            return op

        with patch.object(pingpong, "PingPongGemm", factory):
            return nvfp4_gemm._compile_nvfp4_gemm(
                problem, config, outer_factor_mode, experts, None, False
            )

    with patch.object(nvfp4_gemm, "compile_nvfp4_grouped_gemm", compile_fn):
        yield


def probe(idx, labels):
    shape, plan, _ = whichtest(idx)
    e, c, _k, d, h = shape
    panel = plan["down_panel"] or d
    p = NVFP4Problem(c, panel, h)
    cfg = pingpong_config(fp4=True)
    torch.manual_seed(730)

    def packed(m):
        return torch.randint(256, (e * m, h // 2), dtype=torch.uint8, device="cuda")

    def scale(m):
        return torch.rand(e * m // 128, 1, 1024, device="cuda").to(torch.float8_e4m3fn)

    x, w = packed(c), packed(panel)
    args = (_packed_fp4_view(x), _packed_fp4_view(w), scale(c), scale(panel))
    factor = torch.tensor([0.1, 0.2], device="cuda")
    out = torch.empty(e * c, panel, device="cuda", dtype=torch.bfloat16)
    graphs = {}
    for key in ["base", *labels]:
        print(key, flush=True)
        with variant(key) if key != "base" else nullcontext():
            fn = nvfp4_gemm.compile_nvfp4_grouped_gemm(
                p, cfg, experts=e, outer_factor_mode="pair"
            )
        g = torch.cuda.CUDAGraph()
        fn(*args, out, factor)
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            fn(*args, out, factor)
        graphs[key] = g
    for i in range(3):
        x.random_(0, 256)
        w.random_(0, 256)
        factor.uniform_()
        for name, g in graphs.items():
            out.fill_(float("nan"))
            g.replay()
            if name == "base":
                expected = out.clone()
            else:
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
    samples = {name: [] for name in graphs}
    rng = random.Random(415)
    events = []
    for j in range(20):
        for name in rng.sample(list(graphs), len(graphs)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(32):
                graphs[name].replay()
            b.record()
            if j >= 4:
                events.append((name, a, b))
    torch.cuda.synchronize()
    for name, a, b in events:
        samples[name].append(a.elapsed_time(b) * 1000 / 32)
    print(idx, {key: round(median(x), 3) for key, x in samples.items()}, flush=True)
    return {"shape": shape, "panel": panel, "us": samples}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--plans", nargs="+", choices=list(PLANS), default=list(PLANS))
    p.add_argument("--layer", action="store_true")
    p.add_argument("--joint", action="store_true")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            if a.joint:
                trials = {
                    f"{gate}_{panel}_{scan}": {
                        "gate": gate,
                        "down_panel": panel,
                        "overlap_scan": scan,
                    }
                    for gate in ("tma", "register")
                    for panel in (384, 256)
                    for scan in ("gate_cta", "down_cta", "gate_stream", "down_stream")
                }
                rows.append(
                    run(
                        idx,
                        a.reverse,
                        contexts={name: partial(variant, "double") for name in trials},
                        overrides=trials,
                    )
                )
            elif a.layer:
                rows.append(
                    run(
                        idx,
                        a.reverse,
                        contexts={label: partial(variant, label) for label in a.plans},
                    )
                )
            else:
                rows.append(probe(idx, a.plans))
            a.out.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
