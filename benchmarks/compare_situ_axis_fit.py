"""Weight-grid and gradient-rounding factorial on compiled E32 layers."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from .compare_situ_down_save import variant
from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_one_pass import config
from .situ_axis_fit import BANKS, policy
from .situ_axis_pairs import choose


@torch.no_grad()
def fill(args, dy, seed, init):
    torch.manual_seed(seed)
    x, g, w, _ = args
    x.normal_()
    dy.normal_(std=0.01)
    for weight, std in ((g, 0.02), (w, 0.02 / 12**0.5 if init else 0.02)):
        if init:
            weight.copy_(
                torch.nn.init.trunc_normal_(
                    weight.float(), std=std, a=-2 * std, b=2 * std
                )
            )
        else:
            weight.normal_(std=std)


def run(idx, reverse, selected):
    shape, cfg, *_ = config(idx)
    args, ids, inv, dy = inputs(shape)
    plan = replace(cfg.plan(rotation_size=16, square_weights=True), gate_path="fma")
    names = (
        [f"{k}_{r}" for k in BANKS for r in ("sr", "rn")]
        if not selected
        else ["mx", "base_sr", selected]
    )
    live = {}
    for name in names[::-1] if reverse else names:
        torch.compiler.reset()
        if name == "mx":
            layer, ctx = variant(idx, "mx")
        else:
            layer, ctx = choose(plan, "ssrng"), policy(name)

        def fn(x, g, w, v, op=layer):
            return op(x, g, w, (ids, v, inv))

        with ctx:
            live[name] = capture(fn, args, dy)
        print("captured", name, flush=True)
    doc = {"shape": shape, "reverse": reverse, "draws": []}
    for seed in (731, 732, 733):
        for init in (True, False):
            fill(args, dy, seed, init)
            ref = oracle(args, ids, inv, dy)
            result = {}
            for name in names:
                torch.manual_seed(715)
                times, scores = screen(live[name], ref)
                result[name] = dict(
                    zip(("f", "b", "fb"), [x * 1000 for x in times], strict=True)
                )
                result[name]["scores"] = scores
                if name.endswith("_rn") and name[:-2] + "sr" in live:
                    torch.testing.assert_close(
                        live[name][2], live[name[:-2] + "sr"][2], rtol=0, atol=0
                    )
            doc["draws"].append({"seed": seed, "truncated": init, "data": result})
            if seed == 731:
                print(
                    init,
                    {
                        k: [
                            round(v["fb"], 2),
                            *[round(x[1] * 100, 2) for x in v["scores"]],
                        ]
                        for k, v in result.items()
                    },
                    flush=True,
                )
    if selected:
        doc["pairs"] = {}
        for baseline in ("mx", "base_sr") if reverse else ("base_sr", "mx"):
            result = measure(
                {"mx": live[baseline], "nv": live[selected]}, ("mx", "nv"), 12
            )
            ratios, gain = speed(result["groups"])
            doc["pairs"][baseline] = {**result, "ratios": ratios, "gain": gain}
            print(selected, baseline, gain, flush=True)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("idx", choices=(0, 5), type=int)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--selected")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        a.out.write_text(
            json.dumps(run(a.idx, a.reverse, a.selected), indent=2, allow_nan=False)
            + "\n"
        )
