"""Replay NVFP4 training states and vary only the SiTU backward sources."""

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
from . import masked_partner_source as study

train = trace.train


def run(opt, seed):
    ref = trace.gradients.phase.load_pair(trace.gradients.phase.DEFAULT, opt, seed)[
        "nn"
    ][1]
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
    for key in (*study.MODES, "shadow"):
        a.grad = key
        arms[key] = trace.Arm(
            a,
            "publish",
            ids,
            model_factory=trace.phase.build if key == "shadow" else study.build,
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
                assert torch.equal(
                    arm.model.layers[-1].mlp.down_proj.weight.grad,
                    nv.model.layers[-1].mlp.down_proj.weight.grad,
                )
        for left, right in (("nn", "x"), ("w", "wx")):
            for i, (p, q) in enumerate(
                zip(trace.params(arms[left]), trace.params(arms[right]), strict=True)
            ):
                if i % 4 != 2:
                    assert torch.equal(p.grad, q.grad)
            assert torch.equal(
                arms[left].model.embed_tokens.weight.grad,
                arms[right].model.embed_tokens.weight.grad,
            )
        x = torch.stack(
            [
                torch.stack(
                    [trace.stats(states["shadow"][f], states[key][f]) for f in fields]
                )
                for key in study.MODES
            ]
        )
        assert torch.isfinite(x).all() and not x[:, 0, :, :, 2].any()
        data.append(x.cpu().numpy())
        del states, x
        print(opt, seed, t, nv.history[-1], flush=True)
    return np.stack(data), {
        "opt": opt,
        "seed": seed,
        "fields": fields,
        "modes": study.MODES,
        "steps": trace.STEPS,
        "data": ref["data"],
        "init": ref["init"],
        "device": ref["device"],
        "torch": ref["torch"],
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path, (__file__, trace.__file__, study.__file__, study.source.__file__)
            )
        },
    }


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
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
        study.source.study(),
    ):
        for seed in args.seeds:
            data, meta = run(args.opt, seed)
            with (args.out / f"{args.opt}{seed}.npz").open("xb") as f:
                np.savez_compressed(
                    f, data=data, metadata=json.dumps(meta, allow_nan=False)
                )
            gc.collect()
