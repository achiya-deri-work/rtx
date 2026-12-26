"""Check token ownership and down panels inside a full H128 training pass."""

import argparse
import json
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.experimental_situ_moe import SiTUExpertSchedule
from rtx.kernels import mxfp8_moe_token_reduce as reduce

from .compare_situ_mx import capture, inputs, measure, oracle, screen, speed
from .compare_situ_step import dynamic, schedules


def compiler(threads, values, lanes):
    original = reduce.compile_panel_reduce

    @lru_cache(maxsize=32)
    def build(n, panel, e, c, k, storage_c, width, combine=False):
        if not combine:
            return original(n, panel, e, c, k, storage_c, width, combine)
        assert k <= lanes and panel % values == 0
        kernel = reduce.TokenReduce(
            n, panel, e, c, k, threads, "combine", storage_c, values, lanes
        )
        return reduce._compile(
            kernel, n, panel, e, c, k, storage_c, "combine", values * 2, 16, width
        )

    return build


def compare(idx, root):
    shape, plans = schedules(idx, wide=True)
    row = next(r for r in json.loads(root.read_text()) if r["shape"] == list(shape))
    base = SiTUExpertSchedule(**row["nv"])
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    graphs = {}
    checks = {}
    configs = {}

    def build(name, plan, threads=128, values=4, lanes=32):
        def run(x, g, w, v):
            return dynamic("mx" if name == "mx" else "nv", plan, x, g, w, (ids, v, inv))

        torch.compiler.reset()
        if name != "mx":
            configs[name] = [asdict(plan), threads, values, lanes]
        with patch.object(
            reduce, "compile_panel_reduce", compiler(threads, values, lanes)
        ):
            graphs[name] = capture(run, args, dy)

    build("base", base)
    build("mx", plans["mx"])
    for threads, values, lanes in (
        (64, 4, 32),
        (256, 4, 32),
        (128, 4, 16),
        (128, 8, 16),
        (256, 8, 16),
        (128, 8, 32),
        (128, 8, 8),
        (128, 2, 32),
    ):
        build(f"{threads}_{values}_{lanes}", base, threads, values, lanes)
    for panel in (128, 256, 384, 512):
        if panel != base.down_panel and shape[3] % panel == 0:
            build(f"panel{panel}", replace(base, down_panel=panel))
    build("register", replace(base, gate="register"))

    def check(keys):
        for key in keys:
            torch.manual_seed(821)
            stats = screen(graphs[key], ref)
            checks.setdefault(key, []).append(stats)
            print(idx, key, stats[0], flush=True)

    check(graphs)
    check(reversed(graphs))

    def latency(key):
        return sum(t[0][0] for t in checks[key])

    vec = min((k for k in configs if k[0].isdigit()), key=latency)
    for label in ("register", *[k for k in configs if k.startswith("panel")]):
        name = label + "_" + vec
        build(name, SiTUExpertSchedule(**configs[label][0]), *configs[vec][1:])
        check([name, name])

    for seed in (315, 316, 317):
        torch.manual_seed(seed)
        with torch.no_grad():
            for t, std in zip((*args, dy), (1, 0.02, 0.02, 0.1, 0.01), strict=True):
                t.normal_(std=std)
        for key in configs:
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
    chosen = min((k for k in configs if k != "base"), key=latency)
    pairs = {}
    for arm in ("base", "mx"):
        pair = measure({"mx": graphs[arm], "nv": graphs[chosen]}, ("mx", "nv"), 16)
        ratios, gain = speed(pair["groups"])
        pairs[arm] = dict(pair, ratios=ratios, speedup=gain)
        print(idx, chosen, arm, gain, flush=True)
    return dict(
        shape=shape,
        configs=configs,
        mx=plans["mx"].to_dict(),
        checks=checks,
        chosen=chosen,
        incumbent=pairs["base"],
        **pairs["mx"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for idx in a.indices:
            rows.append(compare(idx, a.source))
            a.out.write_text(json.dumps(rows, allow_nan=False, indent=1) + "\n")
