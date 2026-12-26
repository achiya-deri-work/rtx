"""Replay existing MX training and directly score the paired NVFP4 time budgets."""

import argparse
import gc
import json
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from . import masked_situ_joint as study
from . import report_situ_joint as audit


def run(root, width, opt, seed):
    r = audit.verify(root, width, opt, seed)
    assert r["device"] == str(torch.cuda.get_device_properties(0).uuid) and r[
        "torch"
    ] == str(torch.__version__)
    steps = audit.budgets(r)
    a = study.tokens.source.config(opt, seed)
    a.plans = json.loads((audit.wide.ROOT / f"d{width}/plans.json").read_bytes())
    ids, _ = study.train.batches(study.train.DATA, a)
    extra, window = study.wide.tail.additional_holdout(a)
    assert (
        study.train.job.digest(ids[: a.steps].split(64)) == r["data"]
        and window == r["extra"]
    )
    assert study.train.job.digest([ids[1500:]]) == r["validation"]
    mx, _ = study.capture(a, "mx", ids)
    assert mx.init == r["init"]
    rows = {}
    targets = {t for times in steps.values() for t in times}
    for step in sorted(targets | {1500}):
        while mx.cursor < step:
            mx.advance(min(93, step - mx.cursor))
        study.train.verify(mx, opt)
        assert mx.history == r["history"]["mx"][:step]
        row = {"held": mx.check(ids[1500:])}
        if step == 1500 or any(step == times[-1] for times in steps.values()):
            row["extra"] = mx.check(extra)
        rows[str(step)] = row
    assert (
        rows["1500"]["extra"] == r["final"]["mx"]["native"]
        and rows["1500"]["held"] == r["late"]["mx"][-1][1]
    )
    print(width, opt, seed, steps, flush=True)
    return {
        "width": width,
        "opt": opt,
        "seed": seed,
        "steps": steps,
        "scores": rows,
        "source": audit.digest(Path(__file__)),
        "archive": audit.digest(root / f"d{width}_{opt}{seed}.json"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=audit.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--widths", type=int, choices=audit.NEW, nargs="+", default=list(audit.NEW)
    )
    p.add_argument(
        "--seeds", type=int, choices=audit.SEEDS, nargs="+", default=audit.SEEDS
    )
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    study.train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for width in args.widths:
            for seed in args.seeds:
                path = args.root / f"clock_d{width}_{args.opt}{seed}.json"
                if path.exists():
                    raise FileExistsError(path)
                record = run(args.root, width, args.opt, seed)
                with path.open("x") as f:
                    json.dump(record, f, allow_nan=False)
                gc.collect()
