"""Qualify checked E128 training and isolate evaluation precision by layer family."""

import argparse
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from . import check_situ_packed_restart as test

packed = test.packed
old = test.old
control = test.control
job = test.job
ROOT = test.ROOT
VIEWS = ("mx", "attention", "experts", "last")


def signatures():
    return {
        **packed.signatures(),
        **{
            str(p.resolve().relative_to(Path.cwd())): control.signature(p)
            for p in [
                Path(__file__),
                Path(test.__file__),
                Path(test.state.__file__),
                ROOT / "protocol.md",
            ]
        },
    }


@torch.no_grad()
def copy_model(arm, target):
    banks = {id(p): w.master for p, w in arm.opt.writers}
    src = dict(arm.model.named_parameters())
    dst = dict(target.named_parameters())
    assert len(arm.model.layers) == len(target.layers)
    assert src.keys() == dst.keys() and len(banks) == 2 * len(target.layers)
    for k, t in src.items():
        dst[k].copy_(banks.get(id(t), t))
    source = dict(arm.model.named_buffers())
    for name, t in target.named_buffers():
        assert torch.equal(t, source[name])


def score(arm, target, fn, held):
    copy_model(arm, target)
    out = {}
    for key in VIEWS:
        with ExitStack() as stack:
            for i, (dst, src) in enumerate(
                zip(target.layers, arm.model.layers, strict=True)
            ):
                if key == "experts" or (key == "last" and i < 3):
                    stack.enter_context(patch.object(dst, "self_attn", src.self_attn))
                if key == "attention" or (key == "last" and i < 3):
                    stack.enter_context(patch.object(dst, "mlp", src.mlp))
            out[key] = old.pair.evaluate(fn, held, True)[1]["score"]
    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
    return out


def trial(opt, seed, scratch):
    files = packed.paths(opt, seed)
    refs = {k: control.study.load(p) for k, p in files.items()}
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    ids = control.stream(a, seed)
    held = ids[control.LIMIT :]
    meta = {
        "opt": opt,
        "seed": seed,
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "data": control.digest([ids[:3000]]),
        "validation": control.digest([held]),
    }
    for d in refs.values():
        assert all(d[k] == v for k, v in meta.items())
    timed = seed == 711
    ref = refs["delayed"]
    native = []
    observations = []
    rows = []
    with test.setup(opt) as rewrite:
        arm = test.create(a, ids)
        assert arm.init == ref["init"]
        arm.advance(88)
        native.append(packed.check("delayed", arm, ref, held))
        print("warm", opt, seed, native[-1], flush=True)
        restart = None
        if timed:
            arm, restart = test.restart(a, arm, meta, scratch)
        arm.advance(200 - arm.cursor)
        native.append(packed.check("delayed", arm, ref, held))
        if timed:
            mx = job.Arm(a, "mx", ids)
            assert mx.init == arm.init
            mx.advance(88)
            mx_checks = [packed.check("mx", mx, refs["mx"], held)]
            mx.advance(100)
            mx_checks.append(packed.check("mx", mx, refs["mx"], held))
            for g, s in enumerate(job.ORDERS):
                if g:
                    time.sleep(4)
                for c in s:
                    is_mx = (c == "A") != (opt == "muon")
                    key, u = ("mx", mx) if is_mx else ("delayed", arm)
                    begin = time.perf_counter()
                    gpu = u.advance(100)
                    wall = (time.perf_counter() - begin) * 10
                    value = packed.check(key, u, refs[key], held)
                    (mx_checks if is_mx else native).append(value)
                    rows.append(
                        {
                            "key": key,
                            "group": g,
                            "step": u.cursor,
                            "gpu_ms": gpu,
                            "wall_ms": wall,
                        }
                    )
                print("paired", opt, g, arm.cursor, flush=True)
            assert mx.cursor == arm.cursor == 1800
            mx_history = mx.history
            del mx
        else:
            mx_checks = mx_history = None
        while arm.cursor < 3000:
            arm.advance(100)
            value = packed.check("delayed", arm, ref, held)
            native.append(value)
            if arm.cursor % 500 == 0:
                print("step", opt, seed, arm.cursor, value, flush=True)
            if arm.cursor < 2600:
                continue
            if arm.cursor == 2600:
                with torch.random.fork_rng(devices=[0]):
                    target = job.build(a, "mx")
                    fn = job.objective(target)
            scores = score(arm, target, fn, held)
            # Swapping modules for held-out scoring must leave the packed model unchanged.
            assert old.pair.evaluate(arm.fn, held, True)[1]["score"] == value
            observations.append({"step": arm.cursor, "native": value, **scores})
            print("readout", opt, seed, observations[-1], flush=True)
        assert not arm.opt.repaired and not arm.opt.flags.any()
        assert arm.history == ref["history"][:3000]
        assert all(torch.isfinite(t).all() for t in test.state.named(arm).values())
    return {
        **meta,
        "init": arm.init,
        "history": arm.history,
        "native": native,
        "mx_history": mx_history,
        "mx_checks": mx_checks,
        "scores": observations,
        "restart": restart,
        "rows": rows,
        "repairs": arm.opt.repaired,
        "counts": dict(rewrite.counts),
        "sources": signatures(),
        "controls": {k: control.signature(p) for k, p in files.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=control.SEEDS, default=control.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            dest = args.out / f"{args.opt}{seed}.json"
            if dest.exists():
                raise FileExistsError(dest)
            print("start", args.opt, seed, flush=True)
            control.write(dest, trial(args.opt, seed, args.out))
            print("saved", dest, flush=True)
