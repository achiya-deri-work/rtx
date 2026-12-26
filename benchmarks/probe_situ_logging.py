"""Stress synchronous metric readback and local logging on the E128 graph."""

import argparse
import time
from pathlib import Path
from statistics import median

import torch
from torch._inductor import config

from . import compare_situ_live_loop as pair
from .situ_shared_output import SharedOutput


def window(arm, count, synchronous, log):
    torch.cuda.set_rng_state(arm.rng)
    start = time.perf_counter()
    rows = []
    for i, batch in enumerate(arm.ids[arm.cursor : arm.cursor + count].unbind(), 1):
        metrics = torch.stack(arm.replay(batch))
        if synchronous:
            values = metrics.tolist()
            print(arm.key, arm.cursor + i, *values, file=log, flush=True)
            rows.append(values)
        else:
            rows.append(metrics)
    if not synchronous:
        rows = torch.stack(rows).tolist()
        print(arm.key, arm.cursor + count, *rows[-1], file=log, flush=True)
    elapsed = time.perf_counter() - start
    arm.rng = torch.cuda.get_rng_state()
    arm.cursor += count
    arm.history.extend(rows)
    return 1000 * elapsed / count


def ratios(rows, sync):
    def cost(g, key):
        return median(
            r["ms"] for r in rows if (r["group"], r["key"], r["sync"]) == (g, key, sync)
        )

    return [cost(g, "mx") / cost(g, "nv") for g in range(4)]


def run(opt, path):
    if path.exists():
        raise FileExistsError(path)
    control = pair.control
    ref = {k: control.study.load(p) for k, p in pair.paths(opt).items()}
    args = control.configuration(opt, control.study.load(control.REFERENCE))
    args.seed = 711
    ids = control.stream(args, 711)
    device = str(torch.cuda.get_device_properties(0).uuid)
    assert device == ref["mx"]["device"] == ref["nv"]["device"]
    assert control.digest([ids[:3000]]) == ref["mx"]["data"] == ref["nv"]["data"]
    reverse = opt == "muon"
    rewrite = SharedOutput(
        pair.live.study.inline.ROLES, *((8, 16) if reverse else (4, 32))
    )
    rows = []
    arms = {}
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        control.study.scale.wide_repair_plans(),
        path.with_suffix(".txt").open("x") as log,
    ):
        for key in ("nv", "mx") if reverse else ("mx", "nv"):
            arm = pair.job.Arm(args, "publish" if key == "nv" else "mx", ids)
            arm.advance(88)
            assert arm.history == ref[key]["history"][:100]
            arms[key] = arm
        assert rewrite.counts["shared_dx"] == rewrite.counts["shared_output"] == 4
        for g, order in enumerate(pair.job.ORDERS):
            if g:
                time.sleep(4)
            for label in order:
                key = "nv" if (label == "B") ^ reverse else "mx"
                arm = arms[key]
                first = bool((arm.cursor - 100) // 50 % 2)
                for sync in (first, not first):
                    ms = window(arm, 25, sync, log)
                    rows.append(
                        {
                            "group": g,
                            "key": key,
                            "step": arm.cursor,
                            "sync": sync,
                            "ms": ms,
                        }
                    )
            for key, arm in arms.items():
                assert arm.history == ref[key]["history"][: arm.cursor]
                assert arm.opt.step.item() == arm.cursor
            print(g, rows[-2:], flush=True)
    control.write(
        path,
        {
            "opt": opt,
            "seed": 711,
            "device": device,
            "torch": str(torch.__version__),
            "source": pair.signature(Path(__file__)),
            "counts": dict(rewrite.counts),
            "rows": rows,
            "history": {k: a.history for k, a in arms.items()},
        },
    )
    for sync in (False, True):
        print(sync, ratios(rows, sync), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", choices=("adamw", "muon"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pair.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.opt, args.out)
