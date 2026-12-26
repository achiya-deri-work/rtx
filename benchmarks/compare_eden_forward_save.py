"""Screen full projections including both packs, fresh stochastic dY and both gradients."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from rtx.fp8 import MXFP8Problem

from .compare_eden_pack import paired
from .compare_situ_mx import capture, screen
from .eden_forward_save import project
from .tune_eden_projection import plan

SHAPES = [
    (4096, 512, 512),
    (4096, 512, 1536),
    (8192, 768, 2304),
    (8192, 768, 768),
    (4096, 512, 768),
]
MODES = {
    "direct": {},
    "rht": {"rotate": True},
    "third": {"extra": True},
    "six": {"cheap": True},
    "third6": {"extra": True, "cheap": True},
    "third_rht": {"extra": True, "rotate": True},
}


def run(i, choices, reverse, tune=False):
    m, d, n = SHAPES[i]
    prob = MXFP8Problem(m, n, d)
    mx, mxcfg = plan("mx", 1, prob)
    nv, cfg = plan("nv", [2, 1, 3, 1, 3][i], prob, compact=i in [0, 1, 3], peaks=i == 4)
    arms = {"nv": nv, "mx": mx}
    for key in choices or MODES:
        arms[key] = partial(project, dw_tile=cfg.get("dw_tile", ""), **MODES[key])
    configs = {}
    if tune:
        arms = {}
        for idx in range(4):
            for key in ("mx", "nv", *choices):
                if key == "mx":
                    fn, params = plan("mx", idx, prob)
                elif key == "nv":
                    fn, params = plan("nv", idx, prob, peaks=True)
                else:
                    params = {
                        "k128": idx < 2,
                        "dw_tile": ("64x64", "64x128")[idx % 2],
                        **MODES[key],
                    }
                    fn = partial(project, **params)
                configs[key + str(idx)] = params
                arms[key + str(idx)] = fn
    torch.manual_seed(732)
    x, w, y = [
        torch.randn(*s, device="cuda").mul_(std).bfloat16()
        for s, std in [((m, d), 1), ((n, d), 0.02), ((m, n), 0.01)]
    ]
    ref = (x.float() @ w.float().T, y.float() @ w.float(), y.float().T @ x.float())
    x.requires_grad_()
    w.requires_grad_()
    out = {
        "shape": (m, d, n),
        "nv": cfg,
        "mx": mxcfg,
        "reverse": reverse,
        "screen": {},
        "comparisons": {},
    }
    graphs = {}
    for key in reversed(arms) if reverse else arms:
        torch.compiler.reset()
        graphs[key] = capture(arms[key], (x, w), y)
    for key in list(graphs) + list(reversed(graphs)):
        torch.manual_seed(327)
        ms, scores = screen(graphs[key], ref)
        if key in out["screen"]:
            ms = [
                (a + b) / 2 for a, b in zip(ms, out["screen"][key]["ms"], strict=True)
            ]
        out["screen"][key] = {"ms": ms, "errors": scores}
    for key, row in out["screen"].items():
        print(
            i,
            key,
            [round(t * 1000, 2) for t in row["ms"]],
            [round(s[1], 5) for s in row["errors"]],
            flush=True,
        )
    if tune:
        out["configs"] = configs
        winners = {}
        for key in ("mx", "nv", *choices):
            winner = min(
                (key + str(idx) for idx in range(4)),
                key=lambda k: out["screen"][k]["ms"][2],
            )
            winners[key] = winner
        out["winners"] = winners
        out["nv"] = configs[winners["nv"]]
        out["mx"] = configs[winners["mx"]]
        graphs = {k: graphs[v] for k, v in winners.items()}
        print("winners", i, winners, flush=True)
    for seed in (717, 718, 719):
        torch.manual_seed(seed)
        with torch.no_grad():
            x.normal_()
            w.normal_(std=0.02)
            y.normal_(std=0.01)
        for key, g in graphs.items():
            torch.manual_seed(seed)
            g[0].replay()
            g[1].replay()
            if not all(torch.isfinite(t).all() for t in (g[2], *g[3])):
                raise ValueError(key)
        for key in MODES.keys() & graphs.keys():
            if not MODES[key].get("extra"):
                torch.testing.assert_close(
                    graphs[key][2], graphs["nv"][2], atol=0, rtol=0
                )
    if choices:
        for key in choices:
            out["comparisons"][key] = {}
            for ctrl in ("mx", "nv") if reverse else ("nv", "mx"):
                pair = paired(graphs[ctrl], graphs[key])
                out["comparisons"][key][ctrl] = pair
                print("pair", i, key, ctrl, pair["speedup"], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--pair", nargs="+", choices=list(MODES))
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--tune", action="store_true")
    a = p.parse_args()
    if a.tune and not a.pair:
        p.error("Supply a candidate with --pair for a tuned comparison")
    if a.path.exists():
        raise FileExistsError(a.path)
    out = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            out["rows"].append(run(idx, a.pair, a.reverse, a.tune))
            a.path.write_text(json.dumps(out, allow_nan=False, indent=2))
