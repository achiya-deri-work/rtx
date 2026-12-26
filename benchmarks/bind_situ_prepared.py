"""Check a cached E32 schedule on the graphs that will actually run."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from rtx.autotune.situ_binding import bind_situ_prepared

from . import tune_situ_prepared_layer as layer

base, tune, label = layer.base, layer.tune, layer.label


def sources(idx):
    return {
        **layer.sources(idx),
        **{
            p: layer.writers.tuned.signature(Path(p))
            for p in (
                "rtx/autotune/situ_binding.py",
                "benchmarks/bind_situ_prepared.py",
            )
        },
    }


def run(idx, root, reverse):
    transfer = layer.writers.screen.trace.transfer
    shape = transfer.CASES[idx]
    workload = tune.PreparedWorkload(shape[1] * 8, 512, 32, "adamw", 1)
    folder = root / f"e32_{workload.tokens}_{int(reverse)}"
    path = folder / "bound.json"
    if path.exists():
        raise FileExistsError(path)
    result = tune.tune_situ_prepared(
        workload, recipe=tune.stable_id(layer.sources(idx)), output_dir=folder
    )
    assert result.evaluated_trials == 0
    plans = workload.candidates()
    log = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "workload": asdict(workload),
        "sources": sources(idx),
        "context_id": result.context_id,
        "cached": label(result.config),
    }
    start = time.monotonic()
    specs = transfer.plans(idx)
    work = base.pub.inputs(shape)
    ref = base.pub.oracle(*work)
    arms = {}
    setup = {}
    build_order = plans[1:] + plans[:1]
    for p in build_order[::-1] if reverse else build_order:
        torch.manual_seed(708)
        t = time.monotonic()
        arm = layer.build(p, specs, work, ref)
        arms[p] = arm
        setup[label(p)] = {
            "seconds": time.monotonic() - t,
            "bytes": arm.peak,
            "checks": arm.checks,
        }
    base.verify(
        {"separate": arms[plans[0]], **{label(p): arms[p] for p in plans[1:]}},
        work,
        [label(p) for p in plans[1:]],
    )
    traffic = torch.zeros(64 * 1024**2, device="cuda")

    def reset():
        for arm in arms.values():
            arm.opt.restore(work[0][1:3])

    def measure(confirm=False):
        groups = []
        samples = {p: [] for p in plans}
        for i in range(-1, 4):
            if confirm and i > 0:
                time.sleep(4)
            block = []
            for p in layer.order(plans, i, reverse ^ confirm):
                name = label(p)
                torch.manual_seed(
                    6411 + 100 * i + 1000 * confirm + sum(k == name for k, _ in block)
                )
                block.append((name, base.pub.clock(arms[p], 6, traffic)))
            for p, arm in arms.items():
                base.valid(arm)
                base.equal(arms[plans[0]], arm)
                if i >= 0:
                    samples[p].append([ms[-1] for k, ms in block if k == label(p)])
            if i >= 0:
                groups.append(block)
        log["confirm" if confirm else "search"] = {
            "groups": groups,
            "setup": setup,
            "reverse": reverse ^ confirm,
        }
        return samples

    torch.cuda.synchronize()
    log["setup_s"] = time.monotonic() - start
    t = time.monotonic()
    with torch.random.fork_rng(devices=[0]):
        winner, graph = bind_situ_prepared(
            workload, result.config, arms, measure=measure, reset=reset
        )
    torch.cuda.synchronize()
    assert graph is arms[winner] and not graph.opt.step.item()
    log.update(winner=label(winner), bind_s=time.monotonic() - t)
    print(
        "selected",
        workload.tokens,
        log["cached"],
        log["winner"],
        log["bind_s"],
        flush=True,
    )
    measure(True)
    assert graph is arms[winner]
    reset()
    with path.open("x") as f:
        json.dump(log, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in (0, 5) if a.reverse else (5, 0):
            run(idx, a.folder, a.reverse)
