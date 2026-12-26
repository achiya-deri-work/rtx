"""Pair full E128 training loops through held-out scoring and flushed logging."""

import argparse
import time
from pathlib import Path

import torch
from torch._inductor import config

from . import situ_live_readout as live

ROOT = live.ROOT / "paired"
control = live.control
job = live.job
signature = control.signature
COUNT = 100


def paths(opt):
    return {"mx": control.ROOT / opt / "mx711.json", "nv": live.ROOT / f"{opt}.json"}


def expected(archive, key, step):
    index = step // COUNT - 1
    if key == "mx":
        p = archive["fixed"][index]
        assert p["step"] == step
        return p["native"]
    if step == COUNT:
        return archive["warm"]["mx"]["values"]
    p = archive["rows"][index - 1]
    assert p["step"] == step
    return p["mx"]


def evaluate(fn, held, grad):
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    with torch.set_grad_enabled(grad):
        values = []
        for x in held:
            loss, acc = fn(x)
            values.append(torch.stack((loss.detach(), acc.detach())))
            del loss, acc
        batches = torch.stack(values)
        mean = batches.mean(0).tolist()
    ms = 1000 * (time.perf_counter() - t)
    return batches, {
        "score": mean,
        "ms": ms,
        "extra": torch.cuda.max_memory_allocated() - before,
    }


def compare_batches(ref, other):
    assert ref.shape == other.shape == (16, 2) and torch.isfinite(other).all()
    return {
        "mismatches": (ref != other).sum(0).tolist(),
        "max_delta": (ref - other).abs().amax(0).tolist(),
    }


def block(arm, fn, held, key, archive):
    start = time.perf_counter()
    gpu = arm.advance(COUNT) * COUNT
    train_ms = 1000 * (time.perf_counter() - start)
    reference, tracked = evaluate(fn, held, True)
    print("block", key, arm.cursor, tracked["score"], round(train_ms, 2), flush=True)
    wall = 1000 * (time.perf_counter() - start)
    assert tracked["score"] == expected(archive, key, arm.cursor)
    assert torch.equal(torch.cuda.get_rng_state(), arm.rng)
    alternate, off = evaluate(fn, held, False)
    assert torch.equal(torch.cuda.get_rng_state(), arm.rng)
    return {
        "key": key,
        "step": arm.cursor,
        "gpu_ms": gpu,
        "train_ms": train_ms,
        "wall_ms": wall,
        "tracked": tracked,
        "off": off,
        **compare_batches(reference, alternate),
    }


def run(opt):
    originals = paths(opt)
    archives = {k: control.study.load(p) for k, p in originals.items()}
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = 711
    ids = control.stream(a, 711)
    held = ids[control.LIMIT :]
    meta = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "data": control.digest([ids[:3000]]),
        "validation": control.digest([held]),
        "torch": str(torch.__version__),
    }
    for doc in archives.values():
        assert all(doc[k] == v for k, v in meta.items())
    reverse = opt == "muon"
    rows = []
    warm = {}
    arms = {}
    orders = [
        s.translate(str.maketrans("AB", "BA")) if reverse else s for s in job.ORDERS
    ]
    rewrite = live.study.inline.TrainingSeeds(live.study.inline.ROLES)
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        control.study.scale.wide_repair_plans(),
    ):
        for key in ("nv", "mx") if reverse else ("mx", "nv"):
            start = time.perf_counter()
            arm = job.Arm(a, "publish" if key == "nv" else "mx", ids)
            arm.advance(COUNT - 12)
            train_setup = time.perf_counter() - start
            assert arm.init == archives["mx"]["init"] == archives["nv"]["initial"]
            assert arm.history == archives[key]["history"][:COUNT]
            fn = arm.fn if key == "mx" else job.objective(live.view(arm.model, a))
            orig, tracked = evaluate(fn, held, True)
            assert tracked["score"] == expected(archives[key], key, COUNT)
            alt, off = evaluate(fn, held, False)
            assert torch.equal(arm.rng, torch.cuda.get_rng_state())
            warm[key] = {
                "setup_s": train_setup,
                "tracked": tracked,
                "off": off,
                **compare_batches(orig, alt),
            }
            print("ready", key, warm[key], flush=True)
            del orig, alt
            arms[key] = (arm, fn)
        counts = dict(rewrite.counts)
        assert all(counts[k] == 4 for k in live.study.inline.ROLES)
        assert counts["bytes"] == live.study.inline.REMOVED
        for g, order in enumerate(orders):
            if g:
                time.sleep(4)
            for label in order:
                key = "mx" if label == "A" else "nv"
                record = block(*arms[key], held, key, archives[key])
                rows.append({"group": g, **record})
            for key, (arm, _) in arms.items():
                assert arm.history == archives[key]["history"][: arm.cursor]
        assert dict(rewrite.counts) == counts
        for arm, _ in arms.values():
            assert arm.cursor == arm.opt.step.item() == 1700
            assert all(torch.isfinite(x).all() for x in arm.opt.state())
    return {
        "opt": opt,
        "seed": 711,
        "count": COUNT,
        "gap": 4,
        "orders": orders,
        "protocol": signature(ROOT / "protocol.md"),
        "source": signature(Path(__file__)),
        "live": signature(Path(live.__file__)),
        "controls": {k: signature(p) for k, p in originals.items()},
        **meta,
        "warm": warm,
        "counts": counts,
        "rows": rows,
        "history": {k: v[0].history for k, v in arms.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", choices=("muon", "adamw"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"{args.opt}.json"
    assert not dest.exists()
    control.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        control.write(dest, run(args.opt))
        print("saved", dest, flush=True)
