"""Compare first, last and all SiTU derivative changes at identical states."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import masked_gradient_trace as trace
from . import masked_situ_depth as study

train = study.train


def check(arms):
    nv = arms["nn"]
    for name, arm in arms.items():
        assert arm.history[-1][:2] == nv.history[-1][:2]
        if name == "shadow":
            continue
        assert torch.equal(arm.rng, nv.rng)
        if name.endswith("_first"):
            # The selected gradient paths cannot reach layers closer to the head.
            for p, q in zip(
                list(trace.params(arm))[8:], list(trace.params(nv))[8:], strict=True
            ):
                assert torch.equal(p.grad, q.grad)
        if name.startswith("mx_"):
            assert torch.equal(
                arm.model.layers[-1].mlp.down_proj.weight.grad,
                nv.model.layers[-1].mlp.down_proj.weight.grad,
            )
    # Balancing touches only down dW, never the gradient passed back to the input.
    for where in ("first", "all"):
        a, b = (arms[k + "_" + where] for k in ("save", "both"))
        for i, (p, q) in enumerate(zip(trace.params(a), trace.params(b), strict=True)):
            if i % 4 != 3:
                assert torch.equal(p.grad, q.grad)
        assert torch.equal(
            a.model.embed_tokens.weight.grad, b.model.embed_tokens.weight.grad
        )


def run(opt, seed, path):
    ref = study.split.audit.load_pair(study.split.audit.DEFAULT, opt, seed)["nn"][1]
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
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
    for name in (*study.REPLAY, "shadow"):
        a.grad = name
        arm = trace.Arm(
            a,
            "publish",
            ids,
            model_factory=trace.phase.build if name == "shadow" else study.build,
        )
        assert arm.init == ref["init"]
        arms[name] = arm
    nv = arms["nn"]
    assert all(
        trace.phase.tail.names(arm) == trace.phase.tail.names(nv)
        for arm in arms.values()
    )
    data = []
    fields = ["raw", "update"]
    if opt == "muon":
        fields.extend(("look", "solve"))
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
        check(arms)
        values = torch.stack(
            [
                torch.stack(
                    [trace.stats(states["shadow"][f], states[k][f]) for f in fields]
                )
                for k in study.REPLAY
            ]
        )
        assert torch.isfinite(values).all()
        data.append(values.cpu().numpy())
        del values, states
        print(opt, seed, t, nv.history[-1], flush=True)
    meta = {
        k: ref[k] for k in ("opt", "seed", "init", "device", "torch", "data", "archive")
    }
    meta.update(
        fields=fields,
        steps=trace.STEPS,
        modes=study.REPLAY,
        source={
            **study.hashes(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(Path, (__file__, trace.__file__))
            },
        },
    )
    with path.open("xb") as f:
        np.savez_compressed(
            f, metadata=json.dumps(meta, allow_nan=False), data=np.stack(data)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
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
    ):
        for seed in args.seeds:
            run(args.opt, seed, args.out / f"{args.opt}{seed}.npz")
            gc.collect()
