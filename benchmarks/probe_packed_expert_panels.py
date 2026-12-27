"""Replay the full set of expert projection panels, including token reductions."""

import json
import sys
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.configs.nvfp4 import NVFP4Problem
from rtx.configs.pingpong import pingpong_config
from rtx.fp4 import _packed_fp4_view
from rtx.kernels import pingpong
from rtx.kernels.mxfp8_moe_token_reduce import compile_panel_reduce
from rtx.kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm


def wide(self, problem, config, *, outer_factor_mode, experts):
    pingpong.PingPongGemm.__init__(
        self, problem, config, outer_factor_mode=outer_factor_mode, experts=experts
    )
    self.epi_tile = (64, 64)
    if config.tile_k == 128:
        self.ab_stage = 3
    else:
        self.epi_stage = 2


def data(n, e, c, d, k, combine):
    a, b = [torch.randint(0, 256, (r, k // 2), device="cuda", dtype=torch.uint8) for r in (e * c, e * d)]
    sa, sb = [
        (torch.rand(r * k // 16, device="cuda") * 0.1 + 0.01).to(torch.float8_e4m3fn)
        for r in (e * c, e * d)
    ]
    factors = torch.rand(2 if combine else e * c, device="cuda", dtype=torch.float32)
    inverse = torch.randperm(e * c, device="cuda").view(n, -1)
    ids = torch.argsort(inverse.flatten()).view(e, c) // inverse.size(1)
    weights = torch.rand(e, c, device="cuda")
    return a, b, sa, sb, factors, ids, weights, inverse


def trial(n, e, c, d, combine):
    k = 256 if combine else 512
    a, b, sa, sb, factors, ids, weights, inverse = data(n, e, c, d, k, combine)
    aq, bq = _packed_fp4_view(a), _packed_fp4_view(b).view(d // 128, e * 128, k // 2)
    ax = sa.view(e * c // 128, k // 128, 1024)
    bx = sb.view(d // 128, e, k // 128, 1024)
    result = torch.empty(n, d, device="cuda", dtype=torch.float32 if combine else torch.bfloat16)
    scratch = torch.empty(e * c, 128, device="cuda", dtype=torch.bfloat16)

    def build(tile, wide_store, vector, lanes, threads, half=False):
        panel = 64 if half else 128
        if half:
            from rtx.kernels.situ_half_panel import compile_half_panel

            gemms = [compile_half_panel(e, c, k, j, wide_store, tile, combine=combine) for j in range(2)]
        else:
            gemms = [
                compile_nvfp4_grouped_gemm(
                    NVFP4Problem(c, 128, k),
                    pingpong_config(fp4=True, tile_k=tile),
                    experts=e,
                    outer_factor_mode="pair" if combine else "expert_row",
                    wide_panel=wide_store,
                )
            ]
        reduce = compile_panel_reduce(
            n, panel, e, c, 4, c, d, combine, vector=vector, lanes=lanes, threads=threads
        )
        buf = scratch.flatten()[: e * c * panel].view(-1, panel)

        def run():
            for j in range(d // 128):
                for u, gemm in enumerate(gemms):
                    gemm(aq, bq[j], ax, bx[j], buf, factors)
                    reduce(
                        buf, ids, inverse, weights, buf, result.narrow(1, j * 128 + u * 64, panel), weights
                    )

        run()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            run()
        return g

    def bench(g):
        st, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(5):
            g.replay()
        end.record()
        end.synchronize()
        return st.elapsed_time(end) / 5

    default = (256, False, 4, 32, 128, False)
    base = build(*default)
    ref = result.clone()
    assert ref.isfinite().all()
    rows = []

    def screen(cfg):
        g = build(*cfg)
        g.replay()
        torch.testing.assert_close(result, ref, rtol=0, atol=0)
        a, b = [], []
        for order in ("ABBABAAB", "BAABABBA"):
            for code in order:
                (a if code == "A" else b).append(bench(base if code == "A" else g))
        row = {"config": cfg, "base": a, "candidate": b, "speedup": median(a) / median(b)}
        print(k, cfg, round(median(a), 4), round(median(b), 4), round(row["speedup"], 4), flush=True)
        rows.append(row)

    for tile in (256, 128):
        for stores in (False, True):
            for half in (False, True):
                screen((tile, stores, 4, 16 if half else 32, 128, half))
    for half in (False, True):
        best = max((r for r in rows if r["config"][-1] == half), key=lambda r: r["speedup"])
        for v, l, t in [(8, 8, 128), (8, 16, 128), (4, 16, 256), (8, 16, 256), (4, 8, 128)]:
            if v * l <= (64 if half else 128):
                screen((*best["config"][:2], v, l, t, half))
    return rows


if __name__ == "__main__":
    torch.manual_seed(2026)
    with torch.cuda.stream(torch.cuda.Stream()), patch.object(pingpong.WidePanelGemm, "__init__", wide):
        results = {}
        for name in ("down", "dx"):
            results[name] = trial(51200, 100, 2048, 1024, name == "down")
            Path(sys.argv[1]).write_text(json.dumps(results))
