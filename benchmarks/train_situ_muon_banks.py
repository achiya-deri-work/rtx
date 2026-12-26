"""Cross local weight-gradient sources without changing the visible routed output."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from . import train_situ_bound_gradients as dual
from . import train_situ_muon_rms as study

exact, adam, kernel = study.exact, study.adam, study.kernel
ROOT = exact.ROOT.parent / "banks"
SOURCES = {"nv": (0, 0), "gate_up": (1, 0), "down": (0, 1), "both": (1, 1)}
TRIALS = tuple(SOURCES)[1:]
STEPS = (1, 100, 1000)


def sources(idx):
    return {
        "parent": study.sources(idx),
        "extra": {
            str(p): adam.layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/train_situ_muon_banks.py"),
                Path("benchmarks/train_situ_bound_gradients.py"),
                Path("benchmarks/train_situ_bound_directions.py"),
                Path("benchmarks/train_situ_bound_clip.py"),
                ROOT / "protocol.md",
            )
        },
    }


def select(nv, mx, rule):
    gu, down = [(nv, mx)[i] for i in SOURCES[rule]]
    return (*nv.values[:2], gu.values[2], down.values[3], *nv.values[4:])


def bind(arms, rule):
    group = []
    for (work, nv), (same, mx) in zip(arms["selected"], arms["mx"], strict=True):
        assert work is same
        # Capture the optimizer with direct pointers to the selected dW buffers.
        arm = replace(nv, values=select(nv, mx, rule))
        opt, rates = kernel.bind(arm)
        bound = replace(
            opt,
            graphs=(
                dual.cross.Forward(nv, mx),
                dual.Both(nv.graphs[1], mx.graphs[1]),
                opt.graphs[2],
            ),
        )
        group.append((work, bound, rates, nv, mx))
    return group


class Observe:
    def __init__(self, arm, nv, mx, rule):
        self.arm, self.nv, self.mx, self.rule = arm, nv, mx, rule
        self.step = 0
        self.rows = []

    @torch.no_grad()
    def replay(self):
        self.step += 1
        arm = self.arm
        if self.step not in STEPS:
            arm.graphs[2].replay()
            return
        row = {"step": self.step}
        for i, t in enumerate(select(self.nv, self.mx, self.rule)[:5]):
            assert t is arm.values[i]
        w = adam.weights(arm.opt)
        before = [x.clone() for x in w]
        if self.step == 1:
            digest = adam.job.digest
            row["fixed"] = digest([*before, *arm.values[:2], arm.values[4]])
            for label, source in (("nv", self.nv), ("mx", self.mx), ("used", arm)):
                row[label] = [digest([t]) for t in source.values[2:4]]
        arm.graphs[2].replay()
        if self.step == 1:
            row["after"] = [adam.job.digest([v]) for v in w]
        row["rms"] = []
        for old, new in zip(before, w, strict=True):
            v = (new - old * arm.opt.rates[0]).view(-1, 65536).square().mean(1).sqrt()
            assert (v - 6e-5).abs().max() < 1e-9
            row["rms"].append([len(v), v.min().item(), v.max().item()])
        self.rows.append(row)


def train(t, seed, tensors, group, rule, baseline):
    probes = []
    active = []
    for work, arm, _, nv, mx in group:
        p = Observe(arm, nv, mx, rule)
        active.append((work, replace(arm, graphs=(*arm.graphs[:2], p))))
        probes.append(p)
    end = 100 if rule == "nv" else adam.STEPS
    result = adam.train(t, seed, active, *tensors, end, rule)
    ref = baseline["selected"]
    assert result["init"] == ref["init"]
    assert result["history"][0][:3] == ref["history"][0][:3]
    assert all(p.step == end for p in probes)
    if rule == "nv":
        assert result == dict(
            ref, history=ref["history"][:100], records=ref["records"][:1]
        )
    assert all(
        a["rng"] == b["rng"]
        for a, b in zip(result["records"], ref["records"][: end // 100], strict=True)
    )
    return {
        "seed": seed,
        "rule": rule,
        "hashes": baseline["hashes"],
        "run": result,
        "checks": [p.rows for p in probes],
    }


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
    assert meta["sources"] == exact.parent.sources(idx)
    out = folder / str(tokens)
    out.mkdir(parents=True, exist_ok=False)
    arms = exact.study.capture.graphs(idx, meta)
    config = {k: prior[k] for k in ("device", "torch", "tokens", "plans")}
    assert config["plans"] == [v["winner"] for v in meta["setup"]]
    config["sources"] = sources(idx)
    groups = {rule: bind(arms, rule) for rule in SOURCES}
    adam.corpus.control.write(out / "setup.json", config)
    for i, seed in enumerate(adam.SEEDS):
        baseline = exact.parent.load(exact.ROOT / str(tokens) / f"{seed}.json")
        arrays = adam.data(seed, tokens, adam.STEPS)
        assert [adam.corpus.digest(a) for a in arrays] == baseline["hashes"]
        tensors = [torch.as_tensor(a.astype("int64"), device="cuda") for a in arrays]
        order = TRIALS[i:] + TRIALS[:i]
        for rule in ("nv", *(order if idx else order[::-1])):
            row = train(tokens, seed, tensors, groups[rule], rule, baseline)
            adam.corpus.control.write(out / f"{rule}_{seed}.json", row)
            print("saved", tokens, rule, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.folder, args.tokens)
