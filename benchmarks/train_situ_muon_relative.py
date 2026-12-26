"""A 2 × 2 experiment on the distribution and size of routed Muon steps."""

import argparse
from dataclasses import replace
from math import sqrt
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_situ_muon_rms as cute

exact, adam, kernel = cute.exact, cute.adam, cute.kernel
ROOT = exact.ROOT.parent / "relative"
R = 1 / sqrt(2 * adam.DEPTH)
B = sqrt((2 + R**2) / 3)
FACTORS = {
    "exact": (1.0, 1.0),
    "relative": (1 / B, R / B),
    "reduced": (B, B),
    "down": (1.0, R),
}


def sources(idx):
    return {
        "parent": cute.sources(idx),
        "extra": {
            str(p): adam.layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/train_situ_muon_relative.py"),
                ROOT / "protocol.md",
            )
        },
    }


def bind(arm):
    """Bind two stable rate pointers once. Their values change between runs."""
    route = kernel.launch
    down = arm.opt.rates.new_tensor([1 - exact.LR * 0.1, -exact.LR])
    seen = []

    def dispatch(op, n, d, *args):
        if isinstance(op, (kernel.RMSPack, kernel.RMSPublish)):
            master, direction, partial, rates, *tail = args
            is_down = master.shape[-1] == 128
            seen.append(is_down)
            args = (master, direction, partial, down if is_down else rates, *tail)
        return route(op, n, d, *args)

    with patch.object(kernel, "launch", dispatch):
        trial, gu = kernel.bind(arm)
    assert seen == [False, True] * 3
    return trial, (gu, down)


def measure(probes, factors):
    rows = []
    for step, layer, name, stats in probes:
        target = exact.LR * 0.2 * factors[name == "down"]
        assert stats.shape == (32, 5) and torch.isfinite(stats).all()
        assert (stats[:, 2] - target).abs().max().item() < 1e-9
        rows.append((step, layer, name, stats.tolist()))
    return rows


def run(folder, tokens):
    idx = 5 if tokens == 4096 else 0
    prior = exact.parent.load(exact.ROOT / str(tokens) / "setup.json")
    meta = exact.parent.load(exact.parent.ROOT / str(tokens) / "setup.json")
    assert (
        meta["device"]
        == str(torch.cuda.get_device_properties(0).uuid)
        == prior["device"]
    )
    assert prior["sources"] == exact.sources(idx) and meta["torch"] == str(
        torch.__version__
    )
    out = folder / str(tokens)
    out.mkdir(parents=True, exist_ok=False)
    arms = exact.study.capture.graphs(idx, meta)
    config = {k: prior[k] for k in ("device", "torch", "tokens", "plans")}
    assert config["plans"] == [v["winner"] for v in meta["setup"]]
    config["sources"] = sources(idx)
    config["factors"] = FACTORS
    graphs = {k: [] for k in exact.MODES}
    alive = []
    for key in exact.MODES:
        for work, arm in arms[key]:
            bound, rates = bind(arm)
            alive.append(rates)
            graphs[key].append((work, bound))
    for n, seed in enumerate(adam.SEEDS):
        ref = exact.parent.load(exact.ROOT / str(tokens) / f"{seed}.json")
        arrays = adam.data(seed, tokens, adam.STEPS)
        hashes = [adam.corpus.digest(t) for t in arrays]
        assert hashes == ref["hashes"]
        tensors = [torch.as_tensor(a.astype("int64"), device="cuda") for a in arrays]
        if n == 0:
            for key in exact.MODES:
                trial = adam.train(tokens, seed, graphs[key], *tensors, 100, key)
                assert trial == dict(
                    ref[key],
                    history=ref[key]["history"][:100],
                    records=ref[key]["records"][:1],
                )
                config[key] = trial
            adam.corpus.control.write(out / "setup.json", config)
            print("matched controls", tokens, flush=True)
        rules = list(FACTORS)[1:]
        for i, rule in enumerate(rules[n:] + rules[:n]):
            factors = FACTORS[rule]
            for rates in alive:
                for rate, factor in zip(rates, factors, strict=True):
                    rate[1].fill_(-exact.LR * factor)
            row = {"seed": seed, "hashes": hashes, "rule": rule, "probes": {}}
            for key in exact.MODES[::-1] if (n + i + idx) % 2 else exact.MODES:
                probes = []
                group = []
                for layer, (work, arm) in enumerate(graphs[key]):
                    probe = exact.study.Measure(arm, layer, probes)
                    group.append((work, replace(arm, graphs=(*arm.graphs[:2], probe))))
                result = adam.train(tokens, seed, group, *tensors, adam.STEPS, key)
                assert (
                    result["init"] == ref[key]["init"]
                    and result["history"][0] == ref[key]["history"][0]
                )
                assert all(
                    a["rng"] == b["rng"]
                    for a, b in zip(result["records"], ref[key]["records"], strict=True)
                )
                row[key] = result
                row["probes"][key] = measure(probes, factors)
            adam.corpus.control.write(out / f"{rule}_{seed}.json", row)
            print(
                "saved",
                tokens,
                rule,
                seed,
                [row[k]["records"][-1]["native"] for k in exact.MODES],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.folder, args.tokens)
