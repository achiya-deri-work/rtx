"""Match SiTU dW spans on native D512 states with two MXFP8 backward controls."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import masked_situ_tokens as study
from . import trace_situ_spectrum as spectrum

train = study.train
trace = study.source.trace
tail = study.source.tail
KEYS = study.KEYS[1:]


def run(opt, seed, root):
    raw = (root / f"tokens_{opt}{seed}.json").read_bytes()
    log = json.loads(raw)
    assert log["source"] == study.sources() and log["device"] == str(
        torch.cuda.get_device_properties(0).uuid
    )
    assert log["torch"] == str(torch.__version__)
    a = study.source.config(opt, seed)
    a.grad = "nm"
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == log["data"]
    arms = {
        k: trace.Arm(a, "publish", ids, model_factory=f)
        for k, f in (
            ("16", train.build),
            ("ref", trace.phase.build),
            ("prop", trace.split.build),
        )
    }
    nv = arms["16"]
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    for k in KEYS[1:]:
        arm, counts = study.capture(a, k, ids)
        assert counts == log["counts"][k] and arm.history == log["history"][k][:12]
        src = [*nv.opt.params, *nv.opt.tensors, nv.opt.step]
        extra = list(arm.opt.state())[len(src) :]
        tail.copy_state(arm, [*src, *map(torch.zeros_like, extra)])
        arm.cursor = 0
        arm.rng = nv.rng.clone()
        arm.history.clear()
        arms[k] = arm
    for arm in arms.values():
        assert arm.init == log["init"] and tail.names(arm) == tail.names(nv)
    fields = ["raw", "moment", *(("look", "solve") if opt == "muon" else ()), "update"]
    out = []
    for step in spectrum.STEPS:
        while nv.cursor < step - 1:
            nv.advance(min(93, step - 1 - nv.cursor))
        if step > 1:
            for k, arm in arms.items():
                if k != "16":
                    tail.copy_state(arm, list(nv.opt.state()))
                    arm.cursor = step - 1
                    arm.rng = nv.rng.clone()
        ref, prop = (trace.step(arms[k]) for k in ("ref", "prop"))
        anchor = "look" if opt == "muon" else "moment"
        basis = spectrum.basis(spectrum.matrices(ref[anchor]))
        values = []
        for k in KEYS:
            arm = arms[k]
            st = trace.step(arm)
            assert (
                arm.history[-1][:2]
                == arms["ref"].history[-1][:2]
                == arms["prop"].history[-1][:2]
            )
            if step == 1:
                assert arm.history[0] == log["history"][k][0]
            assert torch.equal(arm.rng, nv.rng)
            # The mixed arm changes attention dW as well. Use the native
            # span-16 attention gradients when checking isolation of SiTU.
            if k == "16":
                attention = st["raw"][:2]
            for i in (0, 1):
                assert torch.equal(st["raw"][i], attention[i]), (step, k, i)
            assert torch.equal(
                arm.model.embed_tokens.weight.grad, nv.model.embed_tokens.weight.grad
            )
            stats = []
            for f in fields:
                x, y, z = (spectrum.matrices(t[f]) for t in (ref, st, prop))
                terms = (x, y, y - x, y - z)
                scores = torch.stack([spectrum.project(t, basis) for t in terms])
                energy = torch.stack([t.square().sum((1, 2)) for t in terms])
                torch.testing.assert_close(
                    scores.sum(-1), energy, rtol=1e-5, atol=1e-24
                )
                stats.append(scores)
            values.append(torch.stack(stats))
            del st
        assert nv.history == log["history"]["16"][:step]
        out.append(torch.stack(values).cpu().numpy())
        print(opt, seed, step, flush=True)
    meta = {
        "opt": opt,
        "seed": seed,
        "steps": spectrum.STEPS,
        "fields": fields,
        "keys": KEYS,
        "cuts": spectrum.CUTS,
        "run": sha256(raw).hexdigest(),
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, spectrum.__file__, trace.__file__))
        },
    }
    return np.stack(out), meta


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
    assert not torch.backends.cuda.matmul.allow_tf32
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            path = args.root / f"tokens_{args.opt}{seed}.npz"
            if path.exists():
                raise FileExistsError(path)
            arr, meta = run(args.opt, seed, args.root)
            with path.open("xb") as f:
                np.savez_compressed(f, data=arr, metadata=json.dumps(meta))
            gc.collect()
