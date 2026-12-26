"""Measure the cost of preparing down dW inputs during H128 forward."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import torch

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_one_pass import build, config
from .situ_down_save import DownSave


def variant(idx, tag):
    if tag in ("mixed_stream", "mx"):
        return build(idx, tag)
    _, cfg, _, _ = config(idx)
    plan = cfg.plan(rotation_size=16, square_weights=True)

    def layer(x, g, w, route):
        ids, weight, inv = route
        return DownSave.apply(x, g, w, weight, ids, inv, plan, tag)

    return layer, nullcontext()


def trial(index, reverse, confirm):
    shape, _, _, row = config(index)
    args, ids, inv, dy = inputs(shape)
    names = (
        ["mixed_stream", "mx", confirm]
        if confirm
        else [
            "mixed_stream",
            "mx",
            "unit",
            "early",
            "late",
            "early6",
            "late6",
            "fused",
            "fused6",
            "both",
            "third",
        ]
    )
    graphs = {}
    for tag in names[::-1] if reverse else names:
        layer, ctx = variant(index, tag)

        def run(x, g, w, v, fn=layer):
            return fn(x, g, w, (ids, v, inv))

        torch.compiler.reset()
        with ctx:
            graphs[tag] = capture(run, args, dy)
    rows = {k: {"us": [], "error": []} for k in names}
    for seed in (724, 725, 726):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        ref = oracle(args, ids, inv, dy)
        for tag in names[:: 1 if seed != 725 else -1]:
            torch.manual_seed(715)
            timing, score = screen(graphs[tag], ref)
            rows[tag]["us"].append([v * 1000 for v in timing])
            rows[tag]["error"].append([p[1] for p in score])
        for tag in names:
            if tag == "mx":
                continue
            torch.manual_seed(seed)
            f, b, y, grads = graphs[tag]
            f.replay()
            b.replay()
            if tag == "mixed_stream":
                state = torch.cuda.get_rng_state()
                base = (y, *grads)
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                fixed = {"both": (0, 1, 4), "third": (), "unit": (0, 1, 2, 3, 4)}
                for i in fixed.get(tag, (0, 1, 2, 4)):
                    torch.testing.assert_close((y, *grads)[i], base[i], atol=0, rtol=0)
                if not confirm and tag == "both":
                    torch.testing.assert_close(
                        grads[2], graphs["early6"][3][2], rtol=0, atol=0
                    )
                if not confirm and tag.startswith(("late", "fused")):
                    other = "early6" if tag.endswith("6") else "early"
                    torch.testing.assert_close(
                        grads[2], graphs[other][3][2], atol=0, rtol=0
                    )
    for tag, checks in rows.items():
        print(
            index,
            tag,
            *[
                [round(median(col), 4) for col in zip(*checks[field], strict=True)]
                for field in ("us", "error")
            ],
            flush=True,
        )
    pairs = {}
    if confirm:
        for tag in ("mx", "mixed_stream") if reverse else ("mixed_stream", "mx"):
            timing = measure(
                {"mx": graphs[tag], "nv": graphs[confirm]}, ("mx", "nv"), 12
            )
            ratios, gain = speed(timing["groups"])
            pairs[tag] = {**timing, "ratios": ratios, "speedup": gain}
            print("pair", index, tag, gain, flush=True)
    return {
        "shape": shape,
        "base": row["nv"],
        "mx": row["mx"],
        "confirm": confirm,
        "reverse": reverse,
        "rows": rows,
        "pairs": pairs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument(
        "--confirm",
        choices=(
            "unit",
            "early",
            "late",
            "early6",
            "late6",
            "fused",
            "fused6",
            "both",
            "third",
        ),
    )
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    out = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.indices:
            out.append(trial(i, a.reverse, a.confirm))
            a.dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
