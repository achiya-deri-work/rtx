"""Retest the 12-step MXFP8 start with fresh D512 seeds and tuned NVFP4."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from . import masked_situ_transfer as trial
from . import report_situ_transfer as audit

train = trial.train
tail = trial.study.wide.tail


def run(root, opt, seed):
    raw = (root / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(raw)
    audit.check(ref, opt, seed)
    a = trial.study.tokens.source.config(opt, seed)
    plan = trial.packed.plan_bytes(512, opt, overlap=True)
    assert sha256(plan).hexdigest() == ref["plans"]
    a.plans = json.loads(plan)
    assert ref["torch"] == str(torch.__version__)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    ids, task = train.batches(train.DATA, a)
    extra, window = trial.holdout(a)
    held = ids[a.steps :]
    assert ref["task"] == task and window == ref["extra"]
    assert train.job.digest([held]) == ref["validation"]
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    arms = {}
    for key in ("mx", "s16"):
        arm, counts = trial.capture(a, key, ids)
        assert counts == ref["counts"][key]
        assert arm.init == ref["init"] and arm.cursor == 12
        assert arm.history == ref["history"][key][:12]
        assert arm.check(held) == ref["checks"][0]["scores"][key]
        arms[key] = arm
    mx, nv = arms["mx"], arms["s16"]
    assert tail.names(mx) == tail.names(nv)
    # Preserve the NVFP4 random stream at the same absolute update as s16.
    tail.copy_state(nv, list(mx.opt.state()))
    nv.history = mx.history.copy()
    train.job.equal(nv.model.parameters(), mx.model.parameters())
    held_scores = []
    for step in (384, 756, 1128, 1500):
        for _ in range(4):
            nv.advance(93)
        train.verify(nv, opt)
        assert nv.cursor == step
        held_scores.append([step, nv.check(held)])
    assert torch.isfinite(torch.tensor(nv.history)).all()
    assert torch.stack([t.isfinite().all() for t in nv.opt.state()]).all()
    rng = sha256(nv.rng.numpy()).hexdigest()
    assert rng == ref["final"]["s16"]["rng"]
    native = nv.check(extra)
    common = train.common_readout(mx, nv, extra, {"mx": mx.check(extra)})["publish"]
    assert native == nv.check(extra)
    print("early", opt, seed, native, common, flush=True)
    return {
        "opt": opt,
        "seed": seed,
        "archive": sha256(raw).hexdigest(),
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, trial.__file__, tail.__file__))
        },
        "steps": nv.cursor,
        "cut": 12,
        "history": nv.history,
        "checks": held_scores,
        "native": native,
        "common": common,
        "rng": rng,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=trial.LOCKED)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=trial.SEEDS, default=trial.SEEDS
    )
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            target = args.root / f"early_{args.opt}{seed}.json"
            if target.exists():
                raise FileExistsError(target)
            result = run(args.root, args.opt, seed)
            with target.open("x") as f:
                json.dump(result, f, allow_nan=False)
            gc.collect()
