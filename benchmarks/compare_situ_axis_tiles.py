"""Match E32 candidate graphs to direct reference outputs, gradients and RNG."""

import argparse
import json
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.experimental_situ_moe import _scatter_dy

from . import situ_axis_tiles, situ_down_save
from .compare_situ_down_save import variant
from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_one_pass import config
from .situ_axis_pairs import choose


def cached(g, inv, stream):
    return _scatter_dy(g, inv, False)


@contextmanager
def schedule(name):
    with ExitStack() as stack:
        for part in name.split("+"):
            if part in ("third", "mx", "rng") or part.startswith("pair"):
                continue
            if part == "cache":
                fn = cached
                attr = "_scatter_dy"
            elif part.startswith("x"):
                cols = int(part[1:3])
                if part[3:] not in ("", "r", "i", "ri"):
                    raise ValueError(part)
                attr = "finish"
                fn = partial(
                    situ_axis_tiles.finish,
                    cols=cols,
                    reverse="r" in part,
                    interleave="i" in part,
                    inline="rng" in name,
                )
            else:
                raise ValueError(part)
            stack.enter_context(patch.object(situ_down_save, attr, fn))
        yield


def graphs(idx, names, reverse):
    shape, *_ = config(idx)
    args, ids, inv, dy = inputs(shape)
    live = {}
    for tag in names[::-1] if reverse else names:
        layer, ctx = variant(idx, "mx" if tag == "mx" else "third")

        if "rng" in tag and not all(
            any(v.startswith(prefix) for v in tag.split("+"))
            for prefix in ("pair", "x")
        ):
            raise ValueError("Inline rounding requires a pair and an X schedule")
        for part in tag.split("+"):
            if part.startswith("pair"):
                if len(part) != 6 or set(part[4:]) - set("sxw"):
                    raise ValueError(part)
                layer = choose(
                    config(idx)[1].plan(rotation_size=16, square_weights=True),
                    part[4:] + ("rng" if "rng" in tag else ""),
                )

        def op(x, g, w, v, fn=layer):
            return fn(x, g, w, (ids, v, inv))

        torch.compiler.reset()
        with ctx, schedule(tag):
            live[tag] = capture(op, args, dy)
    return live, (args, ids, inv, dy)


def trial(idx, names, reverse, confirm):
    shape, _, _, row = config(idx)
    live, (args, ids, inv, dy) = graphs(idx, names, reverse)
    rows = {tag: [] for tag in names}
    for seed in (874, 875, 876):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
            if seed == 876:
                args[0][::9] = 0
                dy[::11] = 0
        ref = oracle(args, ids, inv, dy)
        for tag in names if seed != 875 else names[::-1]:
            torch.manual_seed(715)
            ts, _ = screen(live[tag], ref)
            rows[tag].append([v * 1000 for v in ts])
        for tag in names:
            if tag == "mx":
                continue
            torch.manual_seed(seed)
            f, b, y, grads = live[tag]
            f.replay()
            b.replay()
            if tag == "third":
                state = torch.cuda.get_rng_state()
                base = (y, *grads)
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                torch.testing.assert_close((y, *grads), base, atol=0, rtol=0)
    for tag, v in rows.items():
        print(
            idx, tag, *[round(median(z), 3) for z in zip(*v, strict=True)], flush=True
        )
    pairs = {}
    if confirm:
        for arm in ("mx", "third") if reverse else ("third", "mx"):
            result = measure({"mx": live[arm], "nv": live[confirm]}, ("mx", "nv"), 12)
            ratios, gain = speed(result["groups"])
            pairs[arm] = dict(**result, ratios=ratios, speedup=gain)
            print("pair", idx, arm, gain, flush=True)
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
    p.add_argument("indices", nargs="+", type=int, choices=(0, 5))
    p.add_argument("--reverse", action="store_true")
    m = p.add_mutually_exclusive_group()
    m.add_argument("--confirm")
    m.add_argument(
        "--screen",
        nargs="+",
        default=["x32", "x64", "x32r", "x64r", "x32i", "x64i", "cache"],
    )
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    names = ["third", "mx", a.confirm] if a.confirm else ["third", *a.screen]
    with torch.cuda.stream(torch.cuda.Stream()):
        result = []
        for idx in a.indices:
            result.append(trial(idx, names, a.reverse, a.confirm))
            a.dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
