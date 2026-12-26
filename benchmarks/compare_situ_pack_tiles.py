"""Select a dual pack from complete H128 screens, then replay paired graphs."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.kernels import situ_eden, situ_square_weights

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_publish import gate_schedule
from .compare_situ_step import dynamic, schedules
from .probe_situ_pack_tiles import make
from .probe_situ_partner_tile import geometry
from .situ_cast_row import WideCastRow


def registered_tiles(idx):
    # Lock the choices before the independent verification pass.
    short, wide = "64x32x128", "64x64x256"
    return {
        5: (short, short),
        0: (wide, short),
        1: (wide, wide),
        6: (wide, wide),
        3: (wide, short),
    }[idx]


def study(
    idx,
    partner=False,
    registered=False,
    row=False,
    gradient=False,
    token=False,
    direct=False,
):
    shape, plans = schedules(idx, wide=True)
    plans["nv"] = replace(plans["nv"], grouped_scales=True)
    work = inputs(shape)
    args, ids, inv, dy = work
    ref = oracle(*work)
    configs = {
        "base": ("base", "base"),
        "line": ("line", "line"),
        "gate": ("line", "base"),
        "short": ("line_short", "line"),
        "perm": ("perm", "perm"),
        "reverse": ("reverse", "reverse"),
    }
    if partner:
        configs = {
            "base": ("base", "base"),
            "short": ("32x128", "32x128"),
            "wide": ("64x256", "64x256"),
            "mixed": ("64x256", "32x128"),
            "narrow": ("64x128", "32x128"),
        }
    if registered:
        configs = {"base": ("base", "base"), "registered": registered_tiles(idx)}
    if row:
        configs = {
            "base": (4, False),
            "eight": (8, False),
            "eight_wide": (8, True),
            "sixteen": (16, False),
            "sixteen_wide": (16, True),
        }
        x_tile, z_tile = registered_tiles(idx)
        plans["nv"] = replace(plans["nv"], x_tile=x_tile, z_tile=z_tile)
    if gradient or token or direct:
        x_tile, z_tile = registered_tiles(idx)
        plans["nv"] = replace(plans["nv"], x_tile=x_tile, z_tile=z_tile)
        configs = {"base": (x_tile, z_tile), "scatter_dy": (x_tile, z_tile)}
    if token or direct:
        configs = {
            "base": (x_tile, z_tile),
            "direct" if direct else "token": (x_tile, z_tile),
        }
    graphs = {}
    screens = {}
    unroll = (
        None
        if registered or row or gradient or token or direct
        else {1: 1, 0: 2}.get(idx)
    )
    for name in ("mx", *configs):
        key = "mx" if name == "mx" else "nv"

        plan = plans[key]
        if name == "scatter_dy":
            plan = replace(plan, scatter_dy=True)
        if name in ("token", "direct"):
            plan = replace(plan, dy_tile="64x64x256", scatter_dy=direct)
        if name == "registered":
            a, b = configs[name]
            plan = replace(plan, x_tile=a, z_tile=b)

        def fn(x, g, w, v, key=key, plan=plan):
            return dynamic(key, plan, x, g, w, (ids, v, inv))

        def factory(rows, width, gate, native, panel, name=name):
            return make(configs[name][int(not gate)], rows, width, gate, native, panel)

        def row_factory(rotation_size, name=name):
            if rotation_size != 0 or args[0].shape[-1] % 128 or dy.data_ptr() % 32:
                raise ValueError("Expected aligned unrotated dY")
            vpl, wide = configs[name]
            return WideCastRow(vpl, vpl == 16, 64, wide)

        torch.compiler.reset()
        with (
            (
                patch.object(situ_eden, "CastRow", row_factory)
                if row and name not in ("base", "mx")
                else nullcontext()
            ),
            gate_schedule(unroll),
            (
                nullcontext()
                if registered or row or gradient or token or direct
                else geometry(*configs.get(name, ("base", "base")))
                if partner
                else patch.object(situ_square_weights, "SquareWeights", factory)
            ),
        ):
            graphs[name] = capture(fn, args, dy)
        screens[name] = screen(graphs[name], ref)
        print(idx, name, screens[name][0], flush=True)
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        with torch.no_grad():
            for a, std in zip(args[:3], (1, 0.02, 0.02), strict=True):
                a.normal_(std=std)
            dy.normal_(std=0.01)
        for name in configs:
            torch.manual_seed(seed)
            f, b, y, grads = graphs[name]
            f.replay()
            b.replay()
            if name == "base":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                torch.testing.assert_close(
                    (y, grads), graphs["base"][2:], rtol=0, atol=0
                )
    chosen = min(
        (k for k in configs if k != "base"),
        key=lambda k: screens[k][0][int(partner or row)],
    )
    results = {}
    for left in ("base", "mx"):
        pair = measure({"mx": graphs[left], "nv": graphs[chosen]}, ("mx", "nv"), 12)
        ratios, gain = speed(pair["groups"])
        if left == "base":
            pair["groups"] = [
                [["base" if v[0] == "mx" else "trial", *v[1:]] for v in group]
                for group in pair["groups"]
            ]
            pair["ms"] = {"base": pair["ms"]["mx"], "trial": pair["ms"]["nv"]}
        results[left] = dict(pair, ratios=ratios, speedup=gain)
        print(idx, left, chosen, gain, flush=True)
    return dict(
        shape=shape,
        configs=configs,
        gate_unroll=unroll,
        chosen=chosen,
        partner=partner,
        registered=registered,
        row=row,
        gradient=gradient,
        token=token,
        direct=direct,
        screens=screens,
        nv_schedule=asdict(plans["nv"]),
        mx_config=plans["mx"].to_dict(),
        base=results["base"],
        **results["mx"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--partner", action="store_true")
    modes.add_argument("--registered", action="store_true")
    modes.add_argument("--row", action="store_true")
    modes.add_argument("--gradient", action="store_true")
    modes.add_argument("--token", action="store_true")
    modes.add_argument("--direct", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    data = {"rows": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            data["rows"].append(
                study(
                    idx, a.partner, a.registered, a.row, a.gradient, a.token, a.direct
                )
            )
            a.out.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
