"""Qualify single-quantized X in E32 under the existing six-layer Muon recipe."""

import argparse
import time
from pathlib import Path

import torch

from . import situ_dw_source as kernel
from . import train_situ_bound_muon as parent

adam, base = parent.adam, parent.base
ROOT = parent.ROOT / "source"
load = parent.load


def sources(idx):
    return {
        "parent": parent.sources(idx),
        "additional": {
            str(p): parent.layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/train_situ_dw_source.py"),
                Path("benchmarks/situ_dw_source.py"),
                Path("rtx/kernels/situ_partner_tile.py"),
                ROOT / "protocol.md",
            )
        },
    }


def order(i):
    seq = base.pub.ORDERS[i] if i >= 0 else "AB" * 4
    for j, letter in enumerate(seq):
        key = "original" if letter == "A" else "direct"
        if (j + i) % 4 == 1:
            yield "mx"
        yield key
        if (j + i) % 4 == 2:
            yield "mx"


def compare(idx, plan, work, specs, ref):
    arms = {}
    for k in ("mx", "direct", "original") if idx == 0 else ("original", "direct", "mx"):
        torch.manual_seed(708)
        if k == "mx":
            arm = base.build("mx", specs, work, ref, muon=True)
        elif k == "original":
            arm = parent.muon.build(plan, specs, work, ref)
        else:
            arm = kernel.build(parent.muon.build, plan, specs, work, ref)
        arms[k] = arm
    args, ids, _inv, dy = work
    initial = args[1:3]
    for arm in arms.values():
        arm.opt.restore(initial)
    draws = []
    for n in range(3):
        if n:
            with torch.no_grad():
                torch.manual_seed(634 + n)
                args[0].normal_()
                dy.normal_()
                if n == 2:
                    args[0][::7].zero_()
                    dy[::11].zero_()
            ref = base.pub.oracle(*work)
        err = {}
        for k, arm in arms.items():
            torch.manual_seed(71 + n)
            for graph in arm.graphs[:2]:
                graph.replay()
            if k == "original":
                rng = torch.cuda.get_rng_state()
            if k == "direct":
                other = torch.cuda.get_rng_state()
            err[k] = [
                (a.float() - b.float()).norm().item() / b.float().norm().item()
                for a, b in zip(arm.values[:5], ref, strict=True)
            ]
        assert torch.equal(rng, other)
        for i in range(5):
            assert torch.equal(
                arms["original"].values[i], arms["direct"].values[i]
            ) == (i != 2), i
        draws.append(err)
    print("draws", draws, flush=True)
    # Restore the common synthetic timing sample without changing static addresses.
    fresh = base.pub.inputs((32, ids.shape[1], 4, 512, 128))
    with torch.no_grad():
        args[0].copy_(fresh[0][0])
        dy.copy_(fresh[3])
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    groups = []
    for i in range(-1, 4):
        if i > 0:
            time.sleep(4)
        group = {k: [] for k in arms}
        for arm in arms.values():
            arm.opt.restore(initial)
        for k in order(i):
            torch.manual_seed(7851 + 100 * i + len(group[k]))
            group[k].append(base.pub.clock(arms[k], 6, traffic))
        for arm in arms.values():
            base.valid(arm)
        if i >= 0:
            groups.append(group)
    return {
        "draws": draws,
        "groups": groups,
        "bytes": {k: a.peak for k, a in arms.items()},
        "plan": parent.label(plan),
    }


def run(tokens, folder):
    idx = 5 if tokens == 4096 else 0
    src = parent.ROOT / str(tokens)
    meta = load(src / "setup.json")
    prior = meta["setup"]
    assert meta["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert meta["sources"] == parent.sources(idx) and meta["torch"] == str(
        torch.__version__
    )
    out = folder / str(tokens)
    out.mkdir(parents=True, exist_ok=False)
    plans = {parent.label(p): p for p in parent.workload(tokens).candidates()}
    tr = parent.layer.writers.screen.trace.transfer
    shape = tr.CASES[idx]
    specs = tr.plans(idx)
    work = base.pub.inputs(shape)
    setup = {k: meta[k] for k in ("tokens", "device", "torch")}
    setup.update(sources=sources(idx), plans=[r["winner"] for r in prior])
    timing = compare(
        idx, plans["grouped_direct_max"], work, specs, base.pub.oracle(*work)
    )
    adam.corpus.control.write(out / "timing.json", timing)
    arms = {"original": [], "direct": []}
    for label in setup["plans"]:
        work = base.pub.inputs(shape)
        ref = base.pub.oracle(*work)
        for key, bank in arms.items():
            torch.manual_seed(708)
            args = (plans[label], specs, work, ref)
            arm = (
                parent.muon.build(*args)
                if key == "original"
                else kernel.build(parent.muon.build, *args)
            )
            bank.append((work, arm))
        print("bound", label, flush=True)
    for seed in adam.SEEDS:
        arrays = adam.data(seed, tokens, adam.STEPS)
        tensors = [torch.as_tensor(x.astype("int64"), device="cuda") for x in arrays]
        ref = load(src / f"{seed}.json")
        row = {"seed": seed, "hashes": [adam.corpus.digest(t) for t in arrays]}
        assert ref["hashes"] == row["hashes"]
        nv = ref["selected"]
        if seed == adam.SEEDS[0]:
            ctl = adam.train(tokens, seed, arms["original"], *tensors, 100, "original")
            assert (
                ctl["history"] == nv["history"][:100]
                and ctl["records"] == nv["records"][:1]
            )
            setup["control"] = ctl
            adam.corpus.control.write(out / "setup.json", setup)
        arm = adam.train(tokens, seed, arms["direct"], *tensors, adam.STEPS, "direct")
        assert (
            arm["init"] == nv["init"] and arm["history"][0][:2] == nv["history"][0][:2]
        )
        assert all(
            a["rng"] == b["rng"]
            for a, b in zip(arm["records"], nv["records"], strict=True)
        )
        adam.corpus.control.write(out / f"{seed}.json", {**row, "direct": arm})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    a = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.tokens, a.out)
