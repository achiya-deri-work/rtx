"""Fixed forward, full NVFP4 down dW experiments on masked bytes."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import dense_down_source as src
from . import masked_gradient_trace as trace
from . import masked_partner_source as parent

split = parent.split
train = parent.train


def hashes():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                src.__file__,
                src.base.__file__,
                parent.__file__,
                trace.__file__,
            ),
        )
    }


def trial(*args):
    result = parent._trial(*args)
    result["study"] = hashes()
    return result


def replay(opt, seed, out):
    ref = split.audit.load_pair(split.audit.DEFAULT, opt, seed)["nn"][1]
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid) and ref[
        "torch"
    ] == str(torch.__version__)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((trace.phase.ROOT / "d512" / "plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
        cross=True,
    )
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    arms = {}
    for key in (*src.MODES, "wx", "shadow"):
        a.grad = key
        arms[key] = trace.Arm(
            a,
            "publish",
            ids,
            model_factory=trace.phase.build if key == "shadow" else parent.build,
        )
    nv = arms["nn"]
    assert all(
        t.init == ref["init"]
        and trace.phase.tail.names(t) == trace.phase.tail.names(nv)
        for t in arms.values()
    )
    fields = [k for k in trace.FIELDS if opt == "muon" or k not in ("look", "solve")]
    data = []
    for t in trace.STEPS:
        while nv.cursor < t - 1:
            nv.advance(min(93, t - 1 - nv.cursor))
        for name, arm in arms.items():
            if name != "nn" and t > 1:
                trace.phase.tail.copy_state(arm, list(nv.opt.state()))
                arm.cursor = t - 1
                arm.rng = nv.rng.clone()
        states = {k: trace.step(arm) for k, arm in arms.items()}
        assert nv.history == ref["history"]["B"][:t]
        for name, arm in arms.items():
            assert arm.history[-1][:2] == nv.history[-1][:2]
            if name != "shadow":
                assert torch.equal(arm.rng, nv.rng)
        for name in src.MODES[1:]:
            arm = arms[name]
            control = arms["wx"] if name == "full" else nv
            for i, (p, q) in enumerate(
                zip(trace.params(control), trace.params(arm), strict=True)
            ):
                if i % 4 != 3:
                    assert torch.equal(p.grad, q.grad)
            assert torch.equal(
                control.model.embed_tokens.weight.grad,
                arm.model.embed_tokens.weight.grad,
            )
        x = torch.stack(
            [
                torch.stack(
                    [trace.stats(states["shadow"][f], states[key][f]) for f in fields]
                )
                for key in src.MODES
            ]
        )
        assert torch.isfinite(x).all() and not x[:, 0, :, :, 2].any()
        data.append(x.cpu().numpy())
        del states, x
        print(opt, seed, t, nv.history[-1], flush=True)
    meta = {
        "opt": opt,
        "seed": seed,
        "fields": fields,
        "modes": src.MODES,
        "steps": trace.STEPS,
        "data": ref["data"],
        "init": ref["init"],
        "device": ref["device"],
        "torch": ref["torch"],
        "source": hashes(),
    }
    with (out / f"{opt}{seed}.npz").open("xb") as f:
        np.savez_compressed(
            f, data=np.stack(data), metadata=json.dumps(meta, allow_nan=False)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=128),
        torch.cuda.stream(torch.cuda.Stream()),
        src.study(),
        patch.object(parent, "source", src),
        patch.object(split, "GRADS", src.MODES),
        patch.object(split, "build", parent.build),
        patch.object(split, "trial", trial),
    ):
        for seed in args.seeds:
            (replay if args.replay else split.run)(args.opt, seed, args.out)
            gc.collect()
