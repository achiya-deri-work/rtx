"""Transfer the checked E32 training schedules to full expert-only Muon."""

import argparse
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.autotune.situ_binding import bind_situ_prepared
from rtx.autotune.situ_expert_muon import ExpertMuonWorkload

from . import situ_e32_muon as muon
from . import train_situ_bound as adam
from .report_situ_bound import load

layer, base, tune, label = adam.layer, adam.base, adam.tune, adam.label
ROOT = adam.ROOT / "muon"


def sources(idx):
    return {
        "decoder": adam.sources(idx),
        "solver": {
            str(p): layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/train_situ_bound_muon.py"),
                Path("benchmarks/situ_e32_muon.py"),
                Path("benchmarks/situ_h128_muon.py"),
                Path("benchmarks/compare_situ_pack_policy.py"),
                Path("rtx/autotune/situ_expert_muon.py"),
                Path("rtx/kernels/expert_muon.py"),
                Path("rtx/kernels/expert_muon_apply.py"),
                Path("rtx/kernels/expert_gram_sym.py"),
                ROOT / "protocol.md",
            )
        },
    }


def workload(tokens):
    return ExpertMuonWorkload(tokens, 512, 32, "expert_muon", 1)


def cold(idx, reverse, work, folder):
    record = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "workload": asdict(work),
        "reverse": reverse,
        "sources": sources(idx),
    }

    def compare(ps):
        with patch.object(layer, "build", muon.build):
            return layer.compare(idx, ps, reverse, record)

    result = tune.tune_situ_prepared(
        work,
        recipe=tune.stable_id(record["sources"]),
        output_dir=folder,
        measure=compare,
    )
    assert result.evaluated_trials == 6
    record["selection"] = asdict(result)
    print("cold", work.tokens, label(result.config), flush=True)
    adam.corpus.control.write(folder / "cold.json", record)


def prepare(idx, reverse, number, workload, cached):
    tr = layer.writers.screen.trace.transfer
    specs = tr.plans(idx)
    work = base.pub.inputs(tr.CASES[idx])
    ref = base.pub.oracle(*work)
    plans = workload.candidates()
    arms = {}
    order = plans[number:] + plans[:number]
    for p in order[::-1] if reverse else order:
        torch.manual_seed(708)
        arms[p] = muon.build(p, specs, work, ref)
    mx = base.build("mx", specs, work, ref, muon=True)
    assert mx.opt.optimizer == "cute"
    base.verify(
        {"separate": arms[plans[0]], **{label(p): arms[p] for p in plans[1:]}},
        work,
        [label(p) for p in plans[1:]],
    )
    traffic = torch.zeros(64 * 1024**2, device="cuda")

    def reset():
        for arm in arms.values():
            arm.opt.restore(work[0][1:3])

    log = {"cached": label(cached)}

    def measure(confirm=False):
        samples = {p: [] for p in plans}
        for i in range(-1, 4):
            block = {p: [] for p in plans}
            for p in layer.order(plans, i, reverse ^ confirm):
                torch.manual_seed(8751 + 100 * i + 1000 * confirm + len(block[p]))
                block[p].append(base.pub.clock(arms[p], 6, traffic)[-1])
            for p in plans:
                base.valid(arms[p])
                base.equal(arms[plans[0]], arms[p])
                if i >= 0:
                    samples[p].append(block[p])
        log["confirm" if confirm else "samples"] = {label(p): samples[p] for p in plans}
        return samples

    with torch.random.fork_rng(devices=[0]):
        winner, graph = bind_situ_prepared(
            workload, cached, arms, measure=measure, reset=reset
        )
        log["winner"] = label(winner)
        measure(True)
        reset()
    assert graph is arms[winner]
    print("resident", number, label(winner), flush=True)
    return {
        k: (work, v)
        for k, v in (("selected", graph), ("reference", arms[plans[0]]), ("mx", mx))
    }, log


def run(idx, reverse, work, out):
    meta = load(out / "cold.json")
    source = sources(idx)
    assert meta["sources"] == source and meta["device"] == str(
        torch.cuda.get_device_properties(0).uuid
    )
    result = tune.tune_situ_prepared(
        work, recipe=tune.stable_id(source), output_dir=out
    )
    assert result.evaluated_trials == 0 and result.session_id == "cache"
    assert (
        result.context_id == meta["selection"]["context_id"]
        and asdict(result.config) == meta["selection"]["config"]
    )
    groups = []
    logs = []
    for i in range(adam.DEPTH):
        arms, log = prepare(idx, reverse, i, work, result.config)
        logs.append(log)
        groups.append(arms)
    adam.corpus.control.write(
        out / "setup.json",
        {
            "device": meta["device"],
            "torch": str(torch.__version__),
            "sources": source,
            "tokens": work.tokens,
            "setup": logs,
            "selection": asdict(result),
        },
    )
    for n, seed in enumerate(adam.SEEDS):
        arrays = adam.data(seed, work.tokens, adam.STEPS)
        tensors = [torch.as_tensor(t.astype("int64"), device="cuda") for t in arrays]
        row = {"seed": seed, "hashes": [adam.corpus.digest(t) for t in arrays]}
        prior = load(adam.ROOT / str(work.tokens) / f"{seed}.json")
        assert row["hashes"] == prior["hashes"]
        keys = ["selected", "reference", "mx"]
        for key in keys[n:] + keys[:n]:
            row[key] = adam.train(
                work.tokens, seed, [g[key] for g in groups], *tensors, adam.STEPS, key
            )
            assert row[key]["init"] == prior[key]["init"]
            assert row[key]["history"][0] == prior[key]["history"][0]
            if "reference" in row and "selected" in row:
                assert row["reference"] == row["selected"], (
                    "Muon schedule changed training"
                )
        adam.corpus.control.write(out / f"{seed}.json", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    p.add_argument("--search", action="store_true")
    a = p.parse_args()
    idx = 0 if a.tokens == 8192 else 5
    folder = a.out / str(a.tokens)
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        if a.search:
            folder.mkdir(parents=True, exist_ok=False)
            cold(idx, idx == 0, workload(a.tokens), folder)
        else:
            run(idx, idx == 0, workload(a.tokens), folder)
