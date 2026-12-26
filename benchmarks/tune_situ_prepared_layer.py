"""E32 paired optimizer and backward tuning, with independent graph rebuild."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.autotune import situ_prepared as tune

from . import compare_situ_adjoint_peaks as peak
from . import compare_situ_e32_pack as writers
from .tune_situ_prepared import ROOT, label

base = writers.base


def sources(idx):
    return {
        **peak.sources(idx),
        **writers.sources(idx),
        **{
            str(p): writers.tuned.signature(p)
            for p in (
                Path("benchmarks/tune_situ_prepared_layer.py"),
                Path("benchmarks/tune_situ_prepared.py"),
                Path("rtx/autotune/situ_prepared.py"),
                ROOT / "protocol.md",
            )
        },
    }


def build(p, plans, work, ref):
    writer = {"per_bank": base.Update, "grouped": writers.Grouped}[p.publication]
    with patch.object(base, "Update", writer):
        if p.backward == "gate":
            result = peak.old.screen.build("current", plans, work, ref)
        else:
            result = peak.screen.build(
                {"restore": "current", "direct_max": peak.PLAN}[p.backward],
                plans,
                work,
                ref,
            )
    assert type(result.opt) is writer
    return result


def order(plans, i, reverse):
    # Two mirrored pairs. Each schedule occupies complementary positions.
    for offset in (0, 3):
        j = (i + offset) % len(plans)
        permutation = plans[j:] + plans[:j]
        if reverse:
            permutation = permutation[::-1]
        yield from permutation
        yield from permutation[::-1]


def compare(idx, plans, reverse, record):
    t = writers.screen.trace.transfer
    specs = t.plans(idx)
    work = base.pub.inputs(t.CASES[idx])
    ref = base.pub.oracle(*work)
    arms = {}
    setup = {}
    for p in plans[::-1] if reverse else plans:
        torch.manual_seed(708)
        start = time.monotonic()
        print("build", idx, label(p), flush=True)
        arm = build(p, specs, work, ref)
        setup[label(p)] = {
            "seconds": time.monotonic() - start,
            "bytes": arm.peak,
            "checks": arm.checks,
        }
        arms[p] = arm
    base.verify(
        {"separate": arms[plans[0]], **{label(p): arms[p] for p in plans[1:]}},
        work,
        [label(p) for p in plans[1:]],
    )
    for arm in arms.values():
        arm.opt.restore(work[0][1:3])
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    groups = []
    samples = {p: [] for p in plans}
    for i in range(-1, 4):
        if i > 0:
            time.sleep(4)
        block = []
        for p in order(plans, i, reverse):
            name = label(p)
            torch.manual_seed(6411 + 100 * i + sum(r[0] == name for r in block))
            block.append((name, base.pub.clock(arms[p], 6, traffic)))
        for p, arm in arms.items():
            base.valid(arm)
            base.equal(arms[plans[0]], arm)
            if i >= 0:
                samples[p].append([ms[-1] for k, ms in block if k == label(p)])
        if i >= 0:
            groups.append(block)
        print("matched", idx, i, flush=True)
    record.update(setup=setup, groups=groups)
    return samples


def run(idx, root, reverse, reload):
    shape = writers.screen.trace.transfer.CASES[idx]
    assert tuple(shape) == (32, 512 if idx == 5 else 1024, 4, 512, 128)
    work = tune.PreparedWorkload(shape[1] * 8, 512, 32, "adamw", 1)
    folder = root / f"e32_{work.tokens}_{int(reverse)}"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / ("reload.json" if reload else "cold.json")
    if path.exists():
        raise FileExistsError(path)
    log = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "workload": asdict(work),
        "sources": sources(idx),
        "reverse": reverse ^ reload,
    }
    rng = torch.cuda.get_rng_state()
    result = tune.tune_situ_prepared(
        work,
        recipe=tune.stable_id(log["sources"]),
        output_dir=folder,
        measure=None if reload else lambda ps: compare(idx, ps, reverse, log),
    )
    assert torch.equal(rng, torch.cuda.get_rng_state())
    log["selection"] = asdict(result)
    assert result.evaluated_trials == (0 if reload else len(work.candidates()))
    if reload:
        cold = json.loads((folder / "cold.json").read_text())
        assert all(
            cold["selection"][k] == log["selection"][k]
            for k in ("context_id", "config", "median_ms", "winner_decision")
        )
        # Dispatch the loaded winner itself as part of the verification run.
        ps = tuple(
            result.config if p == result.config else p for p in work.candidates()
        )
        compare(idx, ps, not reverse, log)
    print("selected", shape, label(result.config), flush=True)
    with path.open("x") as f:
        json.dump(log, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in (0, 5) if a.reverse else (5, 0):
            run(idx, a.folder, a.reverse, a.reload)
