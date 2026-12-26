"""Time the dense partner transpose in D512 training projections."""

import argparse
import json
from pathlib import Path

import torch

from .compare_situ_mx import capture, measure, screen, speed
from .situ_dense_tile import tile
from .tune_eden_projection import MXFP8Problem, plan


def run(n):
    peaks = n == 768
    path = Path("docs/nvfp4_goal") / (
        "projexpanded.json" if peaks else "projcompact.json"
    )
    m, d = 4096, 512
    row = next(
        r for r in json.loads(path.read_text())["rows"] if r["shape"] == [m, d, n]
    )
    torch.manual_seed(721)
    x = torch.randn(m, d, device="cuda").bfloat16().requires_grad_()
    w = torch.randn(n, d, device="cuda").mul_(0.02).bfloat16().requires_grad_()
    dy = torch.randn(m, n, device="cuda").mul_(0.01).bfloat16()
    ref = x.float() @ w.float().T, dy.float() @ w.float(), dy.float().T @ x.float()
    graphs, checks = {}, {}
    variants = ("base", "32x128", "64x256", "64x128")
    for label in (*variants, "mx"):
        arm = "mx" if label == "mx" else "nv"
        i = row["selected"][arm]
        fn, cfg = plan(arm, i, MXFP8Problem(m, n, d), compact=True, peaks=peaks)
        assert cfg == row["trials"][arm][i]["config"]
        torch.compiler.reset()
        with tile("base" if arm == "mx" else label):
            graphs[label] = capture(fn, (x, w), dy)
    for label in (*variants, "mx", "mx", *reversed(variants)):
        torch.manual_seed(631)
        checks.setdefault(label, []).append(screen(graphs[label], ref))
    for seed in (612, 613, 614):
        torch.manual_seed(seed)
        with torch.no_grad():
            x.normal_()
            w.normal_(std=0.02)
            dy.normal_(std=0.01)
        for key in variants:
            torch.manual_seed(seed)
            f, b, y, grads = graphs[key]
            f.replay()
            b.replay()
            if key == "base":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                torch.testing.assert_close(
                    (y, grads), graphs["base"][2:], rtol=0, atol=0
                )
    choice = min(variants[1:], key=lambda k: sum(t[0][1] for t in checks[k]))
    pairs = {}
    for arm in ("base", "mx"):
        pair = measure({"mx": graphs[arm], "nv": graphs[choice]}, ("mx", "nv"), 16)
        ratios, gain = speed(pair["groups"])
        pairs[arm] = dict(pair, ratios=ratios, speedup=gain)
        print(n, choice, arm, gain, flush=True)
    return dict(
        shape=[m, d, n],
        source=path.name,
        selected=row["selected"],
        checks=checks,
        choice=choice,
        incumbent=pairs["base"],
        **pairs["mx"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output path")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for n in (1536, 768, 512):
            rows.append(run(n))
            a.out.write_text(json.dumps(rows, allow_nan=False, indent=1) + "\n")
