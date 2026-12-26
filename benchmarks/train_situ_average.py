"""Fixed-token E128 readout of the mean of eight recent FP32 master snapshots."""

import argparse
import gc
from contextlib import contextmanager
from pathlib import Path

import torch
from torch._inductor import config

from . import train_situ_finish as study

inline = study.inline
control = study.control
ROOT = inline.ROOT / "average"
SAMPLES = 8
STRIDE = 8


def schedule(end):
    return list(range(end - (SAMPLES - 1) * STRIDE, end + 1, STRIDE))


def reference(opt, key, seed):
    return (
        inline.ROOT / opt / f"inline{seed}.json"
        if key == "nv"
        else control.ROOT / opt / f"mx{seed}.json"
    )


def masters(opt):
    groups = [*opt.ordinary, *opt.embedded, *opt.banks]
    lookup = {id(p): m for p, m, *_ in groups}
    assert len(groups) == len(lookup) == len(opt.params)
    values = [lookup[id(p)] for p in opt.params]
    for p, m in zip(opt.params, values, strict=True):
        assert m.dtype == torch.float32 and p.shape == m.shape and m.device == p.device
        assert m.data_ptr() != p.data_ptr()
    return values


@torch.no_grad()
def refresh(model):
    for layer in model.layers:
        bank = layer.mlp
        if bank.publish:
            a, b = study.job.summaries((bank.gate_up, bank.down))
            bank.gu_peak.copy_(a)
            bank.down_peak.copy_(b)


@torch.no_grad()
def install(model, values):
    for p, v in zip(model.parameters(), values, strict=True):
        p.copy_(v)
    refresh(model)


@contextmanager
def averaged(model, sums, elapsed):
    backup = [p.detach().clone() for p in model.parameters()]
    try:

        def publish():
            torch._foreach_mul_(sums, 1 / SAMPLES)
            install(model, sums)

        elapsed.append(timed(publish))
        yield
    finally:
        install(model, backup)
        study.job.equal(model.parameters(), backup)


def timed(fn):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    with torch.no_grad():
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def measure(trainer, ref, end, source, sums):
    arm = trainer.live
    costs = []
    for i, point in enumerate(schedule(end)):
        trainer.advance(point)
        op = torch._foreach_add_ if i else torch._foreach_copy_
        costs.append(timed(lambda op=op: op(sums, source)))
    assert arm.history == ref["history"][:end]
    observed = study.score(trainer, arm)
    original = ref["fixed"][end // 100 - 1]
    assert all(original[k] == v for k, v in observed.items())
    with averaged(arm.model, sums, costs):
        candidate = study.score(trainer, arm)
    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
    print("scores", end, observed, candidate, flush=True)
    return {
        "step": end,
        "samples": schedule(end),
        "original": observed,
        "average": candidate,
        "collect_ms": costs[:-1],
        "publish_ms": costs[-1],
        "train_ms": trainer.ms,
    }


def trial(opt, key, seed):
    path = reference(opt, key, seed)
    ref = control.study.load(path)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    ids = control.stream(a, seed)
    assert ref["data"] == control.digest([ids[:3000]])
    assert ref["validation"] == control.digest([ids[control.LIMIT :]])
    rewrite = inline.TrainingSeeds(inline.ROLES)
    with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
        trainer = control.Training(a, "publish" if key == "nv" else "mx", ids, ref)
        arm = trainer.live
        assert arm.history == ref["history"][:100]
        source = masters(arm.opt)
        assert all(rewrite.counts[k] == (4 if key == "nv" else 0) for k in inline.ROLES)
        assert rewrite.counts["bytes"] == (inline.REMOVED if key == "nv" else 0)
        for end in range(200, 2600, 100):
            trainer.advance(end)
            assert arm.history == ref["history"][:end]
            if end % 500 == 0:
                print("verified", opt, key, seed, end, flush=True)
        sums = [torch.empty_like(m) for m in source]
        rows = [measure(trainer, ref, end, source, sums) for end in study.LATE]
        assert all(torch.isfinite(t).all() for t in arm.opt.state())
        return {
            "opt": opt,
            "key": key,
            "seed": seed,
            "device": ref["device"],
            "torch": ref["torch"],
            "init": arm.init,
            "data": ref["data"],
            "validation": ref["validation"],
            "archive": control.signature(path),
            "protocol": control.signature(ROOT / "protocol.md"),
            "script": control.signature(Path(__file__)),
            "setup_s": trainer.setup_s,
            "history": arm.history,
            "rows": rows,
            "counts": dict(rewrite.counts),
            "accumulator_bytes": sum(m.nbytes for m in sums),
            "peak_train_bytes": trainer.peak,
        }


def run(opt, seeds, out):
    folder = out / opt
    folder.mkdir(parents=True, exist_ok=True)
    with control.study.scale.wide_repair_plans():
        for seed in seeds:
            for key in ("nv", "mx"):
                path = folder / f"{key}{seed}.json"
                if path.exists():
                    raise FileExistsError(path)
                gc.collect()
                torch.cuda.empty_cache()
                torch._dynamo.reset()
                print("starting", opt, seed, key, flush=True)
                record = trial(opt, key, seed)
                control.write(path, record)
                print("saved", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", choices=("muon", "adamw"))
    parser.add_argument("seeds", nargs="+", type=int, choices=control.SEEDS)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.opt, args.seeds, args.out)
