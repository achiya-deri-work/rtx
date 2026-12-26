"""Trace the standard D1024 trajectory and two backward interventions at fixed states."""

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
from . import masked_rounding_width as wide
from . import report_rounding_width as report

train = wide.train
PAIRS = (("shadow", "nn"), ("shadow", "nearest"), ("nn", "nearest"))


def heads(packed):
    # trace.pack keeps Q,K,V contiguous and groups the D512-sized axis in eights.
    # Recover all 16 logical heads per projection before squared reductions.
    qkv, *rest = packed
    assert qkv.shape == (8, 3, 8, 128 * 1024)
    return (qkv.view(8, 3, 16, 64 * 1024), *rest)


def explicit_plan(plan):
    # The D512 independent backward takes kernel modes directly. Resolve
    # empty D1024 weight-gradient tile names exactly as _SiTU.backward does.
    eden = wide.streams.study.eden
    values = {k: getattr(plan, k) for k in eden._DENSE_FIELDS}
    for key in ("down_dw_tile", "gu_dw_tile"):
        values[key] = values[key] or "plain"
    return SimpleNamespace(**values, rotation_size=16)


class Explicit(train.Dense):
    def forward(self, x):
        study = wide.streams.study
        g, w = self.gate_up_proj.weight, self.down_proj.weight
        flat, plan = study.eden._arguments(x, g, w, 0.5, 16, False, self.plan)
        schedule = explicit_plan(plan)
        unused = x.new_empty((4, 128), dtype=torch.float32)
        return study._Choice.apply(flat, g, w, schedule, "nearest", unused).view_as(x)


def explicit(a, key):
    model = train.build(a, key)
    for layer in model.layers:
        layer.mlp = Explicit(layer.mlp, False, a.plans["situ"])
    return model


def run(root, opt, seed):
    raw = (root / f"{opt}{seed}.json").read_bytes()
    record = json.loads(raw)
    report.validate(record, opt, seed)
    assert record["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert record["torch"] == str(torch.__version__)
    plans = json.loads((wide.tail.ROOT / "d1024/plans.json").read_bytes())
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=plans,
        group_dense_muon=opt == "muon",
        cross=True,
    )
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == record["data"]
    arms = {}
    for key, factory in (
        ("nn", train.build),
        ("nearest", explicit),
        ("shadow", trace.phase.build),
    ):
        arm = trace.Arm(a, "publish", ids, model_factory=factory)
        arms[key] = arm
        assert arm.init == record["init"] and wide.tail.names(arm) == wide.tail.names(
            arms["nn"]
        )
        print("ready", opt, seed, key, flush=True)
    fields = [k for k in trace.FIELDS if opt == "muon" or k not in ("look", "solve")]
    origin = arms["nn"]
    measures, logs = [], []
    for t in trace.STEPS:
        while origin.cursor < t - 1:
            origin.advance(min(93, t - 1 - origin.cursor))
        if t > 1:
            for key in ("shadow", "nearest"):
                target = arms[key]
                wide.tail.copy_state(target, list(origin.opt.state()))
                target.cursor = t - 1
                target.rng = origin.rng.clone()
        states = {k: trace.step(v) for k, v in arms.items()}
        train.verify(origin, opt)
        assert origin.history == record["history"]["nn"][:t]
        assert torch.equal(origin.rng, arms["nearest"].rng)
        assert all(v.history[-1][:2] == origin.history[-1][:2] for v in arms.values())
        if t == 1:
            assert arms["nearest"].history[0] == record["history"]["nearest"][0]
        x = torch.stack(
            [
                torch.stack(
                    [
                        trace.stats(heads(states[i][f]), heads(states[j][f]))
                        for f in fields
                    ]
                )
                for i, j in PAIRS
            ]
        )
        assert torch.isfinite(x).all() and not x[:, 0, :, :, 2].any()
        measures.append(x.cpu().numpy())
        logs.append({k: v.history[-1] for k, v in arms.items()})
        del x, states
        print("checked", opt, seed, t, logs[-1]["nn"], flush=True)
    meta = {
        "opt": opt,
        "seed": seed,
        "run": sha256(raw).hexdigest(),
        "steps": trace.STEPS,
        "fields": fields,
        "pairs": PAIRS,
        "metrics": trace.METRICS,
        "logs": logs,
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (__file__, trace.__file__, trace.phase.__file__, trace.solver.__file__),
            )
        },
    }
    return np.stack(measures), meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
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
            path = args.root / f"{args.opt}{seed}.npz"
            if path.exists():
                raise FileExistsError(path)
            data, meta = run(args.root, args.opt, seed)
            with path.open("xb") as f:
                np.savez_compressed(
                    f, data=data, metadata=json.dumps(meta, allow_nan=False)
                )
            print("saved", path, flush=True)
            gc.collect()
