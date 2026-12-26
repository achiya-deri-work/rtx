"""Replay the four D512 gradient packer interventions at identical training states."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from . import isolate_situ_angle as iso
from . import masked_gradient_trace as trace

study, train = iso.study, iso.train
MODES = ("nn", *iso.KEYS)


def run(root, opt, seed):
    raw = (root / f"training_{opt}{seed}.json").read_bytes()
    original = json.loads(raw)
    mixed = (root / f"isolated_{opt}{seed}.json").read_bytes()
    isolated = json.loads(mixed)
    assert isolated["archive"] == sha256(raw).hexdigest()
    assert original["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert original["torch"] == str(torch.__version__)
    plans = json.loads((study.archive.ROOT / "d512/plans.json").read_bytes())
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
    assert train.job.digest(ids[: a.steps].split(64)) == original["data"]
    arms = {
        "reference": trace.Arm(a, "publish", ids, model_factory=trace.phase.build),
        "nn": trace.Arm(a, "publish", ids, model_factory=train.build),
    }
    plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    rules = study.streams.Rules("nearest")
    torch.compiler.reset()
    with config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False):
        for key in iso.KEYS:
            with iso.select(key) as counts:
                # Capture all nine producer invocations before releasing the patch.
                arm = train.DecoderArm(a, "publish", ids, model_factory=train.build)
                assert arm.replay.graph is not None
                arms[key] = arm
            assert dict(counts) == isolated["counts"][key], counts
    assert rules.changed >= 12
    nv = arms["nn"]
    for arm in arms.values():
        assert arm.init == original["init"] and trace.phase.tail.names(
            arm
        ) == trace.phase.tail.names(nv)
    # Restore pre-update weights and zero newly allocated lazy optimizer state.
    for key in iso.KEYS:
        arm = arms[key]
        src = [*nv.opt.params, *nv.opt.tensors, nv.opt.step]
        extra = list(arm.opt.state())[len(src) :]
        trace.phase.tail.copy_state(arm, [*src, *map(torch.zeros_like, extra)])
        arm.cursor = 0
        arm.rng = nv.rng.clone()
        arm.history.clear()
    fields = [f for f in trace.FIELDS if opt == "muon" or f not in ("look", "solve")]
    stats = []
    for t in trace.STEPS:
        while nv.cursor < t - 1:
            nv.advance(min(93, t - 1 - nv.cursor))
        if t > 1:
            for k, arm in arms.items():
                if k != "nn":
                    trace.phase.tail.copy_state(arm, list(nv.opt.state()))
                    arm.cursor = t - 1
                    arm.rng = nv.rng.clone()
        ref = trace.step(arms["reference"])
        values = []
        for k in MODES:
            arm = arms[k]
            data = trace.step(arm)
            assert arm.history[-1][:2] == arms["reference"].history[-1][:2]
            if t == 1:
                expected = isolated if k in iso.NEW else original
                assert arm.history[0] == expected["history"][k][0]
            assert torch.equal(arm.rng, nv.rng)
            values.append(torch.stack([trace.stats(ref[f], data[f]) for f in fields]))
        assert nv.history == original["history"]["nn"][:t]
        x = torch.stack(values)
        assert torch.isfinite(x).all() and not x[:, 0, :, :, 2].any()
        stats.append(x.cpu())
    meta = {
        "opt": opt,
        "seed": seed,
        "run": sha256(mixed).hexdigest(),
        "steps": trace.STEPS,
        "fields": fields,
        "modes": MODES,
        "metrics": trace.METRICS,
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (__file__, trace.__file__, trace.phase.__file__, trace.solver.__file__),
            )
        },
    }
    return torch.stack(stats).numpy(), meta


if __name__ == "__main__":
    import numpy as np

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
            path = args.root / f"trace_{args.opt}{seed}.npz"
            if path.exists():
                raise FileExistsError(path)
            x, meta = run(args.root, args.opt, seed)
            with path.open("xb") as f:
                np.savez_compressed(f, x=x, meta=json.dumps(meta))
            print("saved", path, flush=True)
            gc.collect()
