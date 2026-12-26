"""Fork E128 at late budgets and change training arithmetic for the final 64 updates."""

import argparse
import gc
import time
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_published_model as job
from . import train_situ_projection_rng as inline
from .train_situ_h128_learning import LATE, common_eval

control = inline.control
ROOT = inline.ROOT / "finish64"
LENGTH = 64


def connections(src, dst):
    """Map optimizer-owned live tensors without rebinding captured addresses."""
    assert src.opt.muon == dst.opt.muon and src.init == dst.init
    for arm in (src, dst):
        params = list(arm.model.named_parameters())
        assert all(t is p for (_, t), p in zip(params, arm.opt.params, strict=True))
    assert [k for k, _ in src.model.named_parameters()] == [
        k for k, _ in dst.model.named_parameters()
    ]
    left = list(src.opt.state())
    right = list(dst.opt.state())
    pairs = list(zip(left, right, strict=True))
    for x, y in pairs:
        assert x.shape == y.shape and x.dtype == y.dtype and x.device == y.device
        assert x.data_ptr() != y.data_ptr()
    # The only format-specific buffers are the NVFP4 optimizer maxima.
    source = dict(src.model.named_buffers())
    target = dict(dst.model.named_buffers())
    assert target.keys() <= source.keys()
    assert source.keys() - target.keys() == {
        f"layers.{i}.mlp.{key}_peak" for i in range(4) for key in ("gu", "down")
    }
    for k, v in target.items():
        assert torch.equal(source[k], v), k
    return pairs


@torch.no_grad()
def transfer(src, dst, pairs):
    before, after = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    before.record()
    for x, y in pairs:
        y.copy_(x)
    after.record()
    dst.rng = src.rng.clone()
    dst.cursor = src.cursor
    dst.history = list(src.history)
    after.synchronize()
    assert all(torch.equal(x, y) for x, y in pairs)
    assert dst.opt.step.item() == dst.cursor
    assert all(s["step"].item() == dst.cursor for s in dst.opt.adam.state.values())
    assert torch.equal(src.rng, dst.rng)
    return before.elapsed_time(after)


def at_time(trainer, target):
    arm = trainer.live
    while True:
        left = (target - trainer.ms) * (arm.cursor - 100) / trainer.ms
        if left <= 0.5:
            break
        trainer.advance(arm.cursor + max(1, min(100, int(left * 0.94))))
    assert abs(trainer.ms - target) < 0.001 * target


def score(trainer, arm):
    native = arm.check(trainer.held)
    trainer.common.load_state_dict(arm.model.state_dict(), strict=True)
    return {
        "step": arm.cursor,
        "native": native,
        "bf16": common_eval(trainer.readout, trainer.held),
    }


def branch(trainer, mx, pairs, reference, budget, estimate, archived):
    src = trainer.live
    end = reference["step"]
    target = reference["ms"]
    if budget:
        at_time(trainer, target - estimate)
    else:
        trainer.advance(end - LENGTH)
    prefix = src.cursor
    start = trainer.ms
    copy_ms = transfer(src, mx, pairs)
    tail_ms = mx.advance(LENGTH) * LENGTH
    ms = start + copy_ms + tail_ms
    assert not budget or abs(ms / target - 1) <= 0.002, (ms, target)
    data = score(trainer, mx)
    assert all(torch.isfinite(t).all() for t in mx.opt.state())
    hist = mx.history[prefix:]
    assert len(hist) == LENGTH and torch.isfinite(torch.tensor(hist)).all()
    # The parent continues uninterrupted. The equal-time control can afford
    # additional NVFP4 updates after processing the same tail batches.
    trainer.advance(prefix + LENGTH)
    same = score(trainer, src)
    assert hist != src.history[prefix:]
    if not budget:
        prior = archived["fixed"][end // 100 - 1]
        assert all(same[k] == prior[k] for k in same)
    transfer(src, mx, pairs)
    same_eval = mx.check(trainer.held)
    if budget:
        at_time(trainer, target)
        native = score(trainer, src)
        transfer(src, mx, pairs)
        readout = mx.check(trainer.held)
    else:
        native, readout = same, same_eval
    print(
        "finish",
        "time" if budget else "data",
        end,
        prefix,
        round(ms, 2),
        round(trainer.ms, 2),
        data["native"],
        readout,
        flush=True,
    )
    return {
        "basis": "time" if budget else "data",
        "refstep": end,
        "target_ms": target,
        "prefix": prefix,
        "start_ms": start,
        "copy_ms": copy_ms,
        "tail_ms": tail_ms,
        "ms": ms,
        "control_ms": trainer.ms,
        "finish": data,
        "control": native,
        "readout": readout,
        "same": same,
        "same_eval": same_eval,
        "history": hist,
    }


def trial(opt, seed):
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    ids = control.stream(a, seed)
    baseline = inline.ROOT / opt / f"inline{seed}.json"
    original = control.ROOT / opt / f"mx{seed}.json"
    nv, mx = map(control.study.load, (baseline, original))
    control.match(mx, nv)
    assert nv["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert nv["torch"] == str(torch.__version__)
    assert nv["data"] == control.digest([ids[:3000]])
    assert nv["validation"] == control.digest([ids[control.LIMIT :]])
    rewrite = inline.TrainingSeeds(inline.ROLES)
    torch.cuda.reset_peak_memory_stats()
    with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
        trainer = control.Training(a, "publish", ids, mx)
        src = trainer.live
        assert src.history == nv["history"][:100]
        assert (
            all(rewrite.counts[k] == 4 for k in inline.ROLES)
            and rewrite.counts["bytes"] == inline.REMOVED
        )
        counts = dict(rewrite.counts)
        t = time.monotonic()
        dest = job.Arm(a, "mx", ids)
        extra = time.monotonic() - t
        assert dest.history == mx["history"][:12]
        assert all(rewrite.counts[k] == 4 for k in inline.ROLES)
        assert all(not l.mlp.publish and l.mlp.mode == "mx" for l in dest.model.layers)
        pairs = connections(src, dest)
        print("verified", opt, seed, len(pairs), flush=True)
        while src.cursor < 2500:
            trainer.advance(src.cursor + 100)

        def measure(budget, estimate):
            rows = []
            for p in mx["fixed"][-5:]:
                assert p["step"] in LATE
                row = branch(trainer, dest, pairs, p, budget, estimate, nv)
                estimate = row["tail_ms"] + row["copy_ms"]
                rows.append(row)
            return rows

        rows = measure(False, None)
        rows.extend(measure(True, rows[-1]["tail_ms"] + rows[-1]["copy_ms"]))
        n = min(src.cursor, nv["step"])
        assert n >= 3000 and src.history[:n] == nv["history"][:n]
        assert torch.isfinite(torch.tensor(src.history)).all()
        assert all(torch.isfinite(t).all() for t in src.opt.state())
        return {
            "opt": opt,
            "seed": seed,
            "source": control.signature(Path(__file__)),
            "study": control.signature(ROOT / "protocol.md"),
            "inline": control.signature(baseline),
            "mx": control.signature(original),
            "device": nv["device"],
            "torch": nv["torch"],
            "init": src.init,
            "data": nv["data"],
            "validation": nv["validation"],
            "consumed": control.digest([ids[: src.cursor]]),
            "compiled": counts,
            "tensors": len(pairs),
            "copied_bytes": sum(x.nbytes for x, _ in pairs),
            "peak_bytes": trainer.peak,
            "setup_s": trainer.setup_s,
            "mx_setup_s": extra,
            "history": src.history,
            "intervals": trainer.intervals,
            "rows": rows,
        }


def run(opt, seeds, out):
    out = out / opt
    out.mkdir(exist_ok=True, parents=True)
    assert config.post_grad_custom_pre_pass is None
    with control.study.scale.wide_repair_plans():
        for seed in seeds:
            path = out / f"finish{seed}.json"
            assert not path.exists()
            gc.collect()
            torch.cuda.empty_cache()
            print("start", opt, seed, flush=True)
            result = trial(opt, seed)
            control.write(path, result)
            print("saved", path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=control.SEEDS, default=control.SEEDS
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.opt, args.seeds, args.out)
