"""Control token count, model width and active SiTU width as expert count changes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from rtx.experimental_situ_inductor import e32_schedule
from rtx.experimental_situ_moe import SHARED_SCHEDULE

from . import compare_situ_mx as bench


def compare(d, e, source, reverse, tuned=False):
    torch.compiler.reset()
    torch.manual_seed(711)
    (x, g, w, weights), ids, inv, dy = source
    if not e:
        args = (
            x,
            torch.cat([g[:4, :128], g[:4, 128:]])
            .reshape(1024, d)
            .detach()
            .requires_grad_(),
            w[:4].transpose(0, 1).reshape(d, 512).detach().requires_grad_(),
        )
        ids = inv = None
        kind, plan = "dense", asdict(SHARED_SCHEDULE)
        if tuned:
            screen = Path("docs/nvfp4_goal/masked_e32/jointdw1.json")
            plan.update(json.loads(screen.read_text())["plans"]["nv"])
    else:
        ids = ids.view(e, -1)
        args = (
            x,
            g[:e].detach().requires_grad_(),
            w[:e].detach().requires_grad_(),
            weights.view_as(ids).detach().requires_grad_(),
        )
        kind, plan = "moe", asdict(e32_schedule(8192))
    oracle = bench.oracle(args, ids, inv, dy)
    graphs, checks = {}, {}
    labels = ("nv", "mx") if reverse else ("mx", "nv")
    for arm in labels:
        fn, config = bench.candidate(
            kind, arm, plan, 2 if arm == "mx" and e else 0, ids, inv, rotation_size=16
        )
        graph = bench.capture(fn, args, dy)
        _, scores = bench.screen(graph, oracle)
        graphs[arm] = graph
        checks[arm] = {"config": config, "cosine_rel_l2": scores}
    pair = bench.measure(graphs, labels, 12)
    ratios, speed = bench.speed(pair["groups"])
    print(d, e, speed, flush=True)
    return dict(experts=e, check=checks, ratios=ratios, speed=speed, **pair)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int, choices=(512, 768))
    p.add_argument("out", type=Path)
    p.add_argument("--dense-transfer", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    reverse = a.width == 768
    report = {
        "width": a.width,
        "tokens": 32768,
        "active": 512,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        source = bench.inputs((128, 1024, 4, a.width, 128))
        cases = (128, 32, 0) if reverse else (0, 32, 128)
        for count in (0,) if a.dense_transfer else cases:
            report["rows"].append(
                compare(a.width, count, source, reverse, a.dense_transfer)
            )
            a.out.write_text(json.dumps(report, allow_nan=False) + "\n")
