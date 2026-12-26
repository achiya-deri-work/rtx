"""Time one process from data-ready model construction to 1,500 real updates."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from rtx.autotune.situ_prepared import PreparedWorkload, resolve_prepared_schedule

from . import commission_tuned_encoder as setup
from .check_deep_e128_restart import deep

dense, routed = setup.dense, setup.routed


@contextmanager
def dense_model(width, opt, kind, folder):
    dense.study.load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    dense.job.settings()
    a, ref = setup.dense_args(opt, width)
    ids, task = dense.train.batches(dense.train.DATA, a)
    assert task == ref["task"]
    held = ids[a.steps :]
    assert dense.job.digest(ids[: a.steps].split(64)) == ref["data"]
    assert dense.job.digest([held]) == ref["validation"]

    def make(log):
        def factory(args, key):
            t = perf_counter()
            if kind == "mx":
                plan = setup.read(folder / "mx.json")
                for role, result in plan.items():
                    args.plans[role]["mx"] = result["plan"]
                log["bindings"] = plan
            model = dense.build(args, key)
            if kind == "nv":
                log["bindings"] = dense.tune(model, folder / "training")
                assert all(r["trials"] == 0 for r in log["bindings"])
            log["build_and_bind"] = perf_counter() - t
            return model

        return dense.train.DecoderArm(
            a, "mx" if kind == "mx" else "publish", ids, model_factory=factory
        )

    def finish(arm):
        dense.verify(arm, opt)
        assert all(torch.isfinite(t).all() for t in arm.opt.state())
        return arm.check(held)

    with dense.harness(width) as rule:
        yield ref, make, finish, rule


@contextmanager
def routed_model(opt, kind, folder):
    job = routed.job
    job.control.settings()
    a, ids, held, ref = routed.load(opt, 742)
    pool = torch.cuda.graph_pool_handle()
    original = routed.bound

    def make(log):
        def factory(*args):
            t = perf_counter()
            model = original(*args)
            log["build_and_bind"] = perf_counter() - t
            return model

        mode = "mx"
        if kind == "nv":
            plan, hit = resolve_prepared_schedule(
                PreparedWorkload(32768, 768, 128, opt, 8),
                recipe=routed.recipe(folder, ref),
                output_dir=folder / "empty",
            )
            log["writer"] = {"plan": asdict(plan), "hit": hit}
            mode = plan.publication
        with patch.object(routed, "bound", factory):
            return routed.arm(a, ids, folder, mode, log["bindings"])

    def finish(arm):
        routed.validate(arm, ref, "B" if kind == "nv" else "A")
        return deep.GraphValidation(pool)(arm.fn, held)

    with job.packed.test.setup(opt) as rule, patch.object(job.job.Replay, "pool", pool):
        yield ref, make, finish, rule


def run(board, width, folder, kind):
    path = folder / (kind + ".live.json")
    if path.exists():
        raise FileExistsError(path)
    log = setup.metadata(board, width, kind)
    opt = log["opt"]
    key = "A" if kind == "mx" else "B"
    context = (
        routed_model(opt, kind, folder)
        if width == 768
        else dense_model(width, opt, kind, folder)
    )
    with context as (ref, make, finish, rule):
        assert all(log[k] == ref[k] for k in ("device", "torch", "opt"))
        log["bindings"] = []
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        t = setup.stamp()
        arm = make(log)
        log.update(
            startup=setup.stamp() - t,
            setup_peak=torch.cuda.max_memory_allocated() - before,
            resident=torch.cuda.memory_allocated() - before,
        )
        assert (
            arm.replay.graph is not None
            and arm.init == ref["init"]
            and arm.cursor == 12
        )
        assert arm.history == ref["history"][key][:12]
        assert (arm.opt.dense_plan is not None) == (opt == "muon")
        print("ready", opt, width, kind, log["startup"], flush=True)
        windows = []
        torch.cuda.reset_peak_memory_stats()
        t = setup.stamp()
        for _ in range(16):
            start = perf_counter()
            gpu_ms = arm.advance(93)
            windows.append(
                {
                    "step": arm.cursor,
                    "seconds": perf_counter() - start,
                    "gpu_ms": gpu_ms,
                }
            )
        spent = setup.stamp() - t
        peak = torch.cuda.max_memory_allocated() - before
        assert arm.cursor == arm.replay.count == arm.opt.step.item() == 1500
        assert arm.history == ref["history"][key][:1500]
        assert torch.equal(arm.rng, torch.cuda.get_rng_state())
        assert torch.isfinite(torch.tensor(arm.history)).all()
        score = finish(arm)
        expected = next(
            r["native"] for r in ref["rows"] if r["arm"] == key and r["step"] == 1500
        )
        assert score == expected, (score, expected)
        if width == 768 and kind == "nv":
            work = PreparedWorkload(32768, 768, 128, opt, 8)
            for name in ("publication", "empty"):
                plan, hit = resolve_prepared_schedule(
                    work, recipe=routed.recipe(folder, ref), output_dir=folder / name
                )
                log[name] = {"plan": asdict(plan), "hit": hit}
            assert (
                not log["empty"]["hit"]
                and not (folder / "empty" / "observations.jsonl").exists()
            )
        log.update(
            seed=742,
            step=arm.cursor,
            init=arm.init,
            data=ref["data"],
            validation=ref["validation"],
            score=score,
            history=arm.history,
            peak=peak,
            counts=dict(rule.counts),
            windows=windows,
            seconds=spent,
            source=sha256(Path(__file__).read_bytes()).hexdigest(),
            commission_source=sha256(Path(setup.__file__).read_bytes()).hexdigest(),
        )
    setup.save(path, log)
    print("finished", opt, width, kind, spent, score, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("width", type=int, choices=(512, 768, 1024))
    p.add_argument("folder", type=Path)
    p.add_argument("kind", choices=("mx", "nv"))
    args = p.parse_args()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.board, args.width, args.folder, args.kind)
