"""Run new derivative schedules inside E32 compiled updates with published peaks."""

import argparse
import json
import random
import time
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import profile_situ_e32_paths as paths
from . import screen_situ_e32_tail as gate
from . import situ_e32_gradient as candidate
from . import situ_floor_restore

ROOT = Path("docs/nvfp4_goal/quant_prep/e32_peaks")


def build(idx, key, work, ref, selected):
    if key in ("current", "mx"):
        return paths.build(
            idx, "mx" if key == "mx" else "transplant", work, ref, selected
        )
    old = situ_floor_restore.rewrite
    hits = 0

    def hook(graph, layout):
        nonlocal hits
        old(graph, layout)
        if key == "previous":
            candidate.situ_adjoint_peaks.rewrite(graph, "cta_low")
            hits += 1
        else:
            hits += candidate.rewrite(graph, key)

    original = gate.schedule

    def schedule(c, names):
        if key.startswith(("atomic", "loop", "previous")):
            assert names["hidden"] == "h128"
            names = {k: v for k, v in names.items() if k != "hidden"}
        return original(c, names)

    with (
        patch.object(situ_floor_restore, "rewrite", hook),
        patch.object(gate, "schedule", schedule),
    ):
        result = paths.build(idx, "transplant", work, ref, selected)
    assert hits == 1
    return result


def compare(args):
    idx = 5 if args.tokens == 4096 else 0
    shape, plan = paths.case(idx)
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    records = [json.loads((ROOT / f"reload{i}.json").read_text()) for i in (0, 1)]
    (record,) = [
        v
        for v in records
        if v["device"] == uuid and v["torch"] == str(torch.__version__)
    ]
    (row,) = [v for v in record["rows"] if v["index"] == idx]
    assert list(shape) == row["shape"] and paths.asdict(plan) == row["schedule"]
    pub = paths.pub
    work = pub.inputs(shape)
    ref = pub.oracle(*work)
    names = ["current", *args.keys]
    runs = {}
    for key in names[::-1] if args.reverse else names:
        print(key, flush=True)
        runs[key] = build(idx, key, work, ref, row["selected"])
    params = work[0][1:3]
    with torch.no_grad():
        mutable = (work[0][0], *work[1:])
        saved = [t.clone() for t in mutable]
        for key in args.keys:
            if key == "mx":
                continue
            for r in runs.values():
                r.opt.restore(params)
            pub.check({"nv": runs["current"], "publish": runs[key]}, work)
            for t, v in zip(mutable, saved, strict=True):
                t.copy_(v)
    rng = random.Random(405)
    groups = []
    patterns = ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]
    orders = []
    if args.confirm:
        assert len(args.keys) == 2 and args.keys[1] == "mx"
        for group in patterns:
            if args.reverse:
                group = group.translate(str.maketrans("AB", "BA"))
            orders.append(
                [
                    k
                    for i, letter in enumerate(group)
                    for k in (
                        (["mx"] if i % 4 == 0 else [])
                        + [names[int(letter == "B")]]
                        + (["mx"] if i % 4 == 3 else [])
                    )
                ]
            )
    else:
        orders = [[v for _ in range(12) for v in rng.sample(names, len(names))]]
    warm = [v for _ in range(4) for v in names]
    for i, order in enumerate([warm, *orders]):
        if i > 1:
            time.sleep(4)
        g = {n: [] for n in names}
        for k in order:
            run = runs[k]
            run.opt.restore(params)
            torch.manual_seed(811 + i * 128 + len(g[k]))
            g[k].append([v * 1000 for v in pub.clock(run, 8)])
        if i:
            print(
                {k: round(median(r[1] for r in vals), 3) for k, vals in g.items()},
                flush=True,
            )
            groups.append(g)
    return {
        "device": uuid,
        "torch": str(torch.__version__),
        "selected": row,
        "tokens": args.tokens,
        "reverse": args.reverse,
        "checks": {k: v.checks for k, v in runs.items()},
        "matched_updates": 3,
        "replays": 8,
        "orders": orders,
        "groups_us": groups,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), default=4096)
    p.add_argument(
        "--keys",
        nargs="+",
        default=[
            f"{kind}_{rows}_{reads}"
            for kind in ("warp", "block")
            for rows in (16, 32)
            for reads in ("stream", "keep")
        ],
    )
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = compare(a)
    with a.out.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
