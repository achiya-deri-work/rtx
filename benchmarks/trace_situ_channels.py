"""Sample SiTU channel transforms at identical optimizer states and inputs."""

import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import clock_situ_tokens as clock
from . import masked_situ_channels as trial

study = trial.study
train = trial.train
trace = study.source.trace
tail = study.source.tail
audit = trial.previous
digest = audit.angle.digest


def run(root, opt, seed):
    path = root / f"tokens_{opt}{seed}.json"
    with patch.object(audit, "KEYS", trial.KEYS):
        record = audit.load(root, opt, seed)
    assert record["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert record["torch"] == str(torch.__version__)
    assert record["channel_sources"] == {
        p.name: digest(p) for p in map(Path, (trial.__file__, trial.channel.__file__))
    }
    a = study.source.config(opt, seed)
    a.grad = "nm"
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == record["data"]
    nv = trace.Arm(a, "publish", ids, model_factory=train.build)
    arms = {
        "16": nv,
        "ref": trace.Arm(a, "publish", ids, model_factory=trace.phase.build),
    }
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    for key in trial.KEYS[2:]:
        arm, counts = trial.capture(a, key, ids)
        assert (
            counts == record["counts"][key]
            and arm.history == record["history"][key][:12]
        )
        src = [*nv.opt.params, *nv.opt.tensors, nv.opt.step]
        rest = list(arm.opt.state())[len(src) :]
        tail.copy_state(arm, [*src, *map(torch.zeros_like, rest)])
        arm.cursor = 0
        arm.rng = nv.rng.clone()
        arm.history.clear()
        arms[key] = arm
    for arm in arms.values():
        assert arm.init == record["init"] and tail.names(arm) == tail.names(nv)
    fields = [k for k in trace.FIELDS if opt == "muon" or k not in ("look", "solve")]
    out = []
    for step in trace.STEPS:
        while nv.cursor < step - 1:
            nv.advance(min(93, step - 1 - nv.cursor))
        if step > 1:
            for key, arm in arms.items():
                if key != "16":
                    tail.copy_state(arm, list(nv.opt.state()))
                    arm.cursor = step - 1
                    arm.rng = nv.rng.clone()
        ref = trace.step(arms["ref"])
        base = trace.step(nv)
        assert nv.history == record["history"]["16"][:step]
        assert nv.history[-1][:2] == arms["ref"].history[-1][:2]
        result = []
        for key in trial.KEYS[1:]:
            arm = arms[key]
            st = base if key == "16" else trace.step(arm)
            assert torch.equal(nv.rng, arm.rng)
            assert arm.history[-1][:2] == nv.history[-1][:2]
            if step == 1:
                assert arm.history[-1] == record["history"][key][0]
            down, gate, tokens = trial.channel.PLANS[key]
            if tokens == 16:
                assert torch.equal(st["raw"][3][-1], base["raw"][3][-1])
                if down == 16:
                    assert torch.equal(st["raw"][2][-1], base["raw"][2][-1])
            if down == gate == 16:
                for j in (0, 1):
                    assert torch.equal(st["raw"][j], base["raw"][j])
            elif key == "both":
                changed_attention = [x.clone() for x in st["raw"][:2]]
            elif key == "all":
                for i in (0, 1):
                    assert torch.equal(st["raw"][i], changed_attention[i])
            cell = torch.stack([trace.stats(ref[f], st[f]) for f in fields])
            result.append(cell)
            del st
        values = torch.stack(result)
        assert torch.isfinite(values).all() and not values[:, 0, :, :, 2].any()
        out.append(values.cpu().numpy())
        del ref, base
        print("verified", opt, seed, step, flush=True)
    return np.stack(out), {
        "opt": opt,
        "seed": seed,
        "run": digest(path),
        "steps": trace.STEPS,
        "fields": fields,
        "keys": trial.KEYS[1:],
        "source": {
            p.name: digest(p)
            for p in map(Path, (__file__, trace.__file__, tail.__file__))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    p.add_argument("--mode", choices=("both", "trace", "time"), default="both")
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for s in args.seeds:
            if args.mode != "time":
                dest = args.root / f"tokens_{args.opt}{s}.npz"
                if dest.exists():
                    raise FileExistsError(dest)
                data, meta = run(args.root, args.opt, s)
                with dest.open("xb") as f:
                    np.savez_compressed(f, data=data, metadata=json.dumps(meta))
                gc.collect()
            if args.mode != "trace":
                dest = args.root / f"clock_{args.opt}{s}.json"
                if dest.exists():
                    raise FileExistsError(dest)
                with patch.object(audit, "KEYS", trial.KEYS):
                    item = clock.run(args.opt, s, args.root)
                with dest.open("x") as f:
                    json.dump(item, f, allow_nan=False)
                gc.collect()
