"""Score the same MXFP8 history at the measured time cost of each dW span."""

import argparse
import gc
import json
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from . import masked_situ_tokens as study
from . import report_situ_tokens as audit


def run(opt, seed, root):
    r = audit.load(root, opt, seed)
    plan = audit.budgets(r)
    a = study.source.config(opt, seed)
    assert (
        str(torch.cuda.get_device_properties(0).uuid) == r["device"]
        and str(torch.__version__) == r["torch"]
    )
    ids, _ = study.train.batches(study.train.DATA, a)
    assert study.train.job.digest(ids[: a.steps].split(64)) == r["data"]
    extra, window = study.source.tail.additional_holdout(a)
    assert window == r["extra"]
    arm, _ = study.capture(a, "mx", ids)
    assert arm.init == r["init"]
    scores = {}
    for step in sorted(set(plan.values()) | {a.steps}):
        while arm.cursor < step:
            arm.advance(min(93, step - arm.cursor))
        assert arm.history == r["history"]["mx"][:step]
        study.train.verify(arm, opt)
        scores[str(step)] = arm.check(extra)
    assert scores["1500"] == r["final"]["native"]["mx"]
    print(opt, seed, plan, scores, flush=True)
    return {
        "archive": audit.angle.digest(root / f"tokens_{opt}{seed}.json"),
        "source": audit.angle.digest(Path(__file__)),
        "steps": plan,
        "scores": scores,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=study.train.OPTS)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    study.train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in study.train.SEEDS:
            path = args.root / f"clock_{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            record = run(args.opt, seed, args.root)
            with path.open("x") as f:
                json.dump(record, f, allow_nan=False)
            gc.collect()
