"""Isolate a single three-iteration expert step in the E32 exact-RMS recipe."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from . import probe_situ_muon_alignment as probe

adam, exact, kernel = probe.adam, probe.exact, probe.kernel
ROOT = exact.ROOT.parent / "startup"
EARLY = (1, 10)


def sources(idx):
    return {
        "parent": probe.sources(idx),
        "extra": {
            str(p): adam.layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/train_situ_muon_startup.py"),
                ROOT / "protocol.md",
            )
        },
    }


def three(look, down):
    """Apply three rounds with the original layouts, reduction and rounding."""
    x = look if down else look.view(-1, 128, 512)
    n = len(x)
    norm = torch.linalg.vector_norm(
        x.mT if down else x, dim=(-1, -2), keepdim=True
    ).clamp_min_(1e-7)
    src = x.view(torch.int32)
    dst = torch.empty_like(src)
    launch = kernel.launch
    launch(kernel.NormalizeBF16(65536), n, 1, src, norm)
    gram = kernel.SymGram(
        rows=128,
        width=512,
        bf16=True,
        tall=down,
        stages=3,
        k_step=32,
        single_barrier=True,
    )
    poly = kernel.SymGram(rows=128, width=128, bf16=True, poly=True, stages=2)
    apply = kernel.BF16Apply(
        down=down, hidden=128, width=512, stages=3, single_barrier=True
    )
    g = x.new_empty((n, 128, 64), dtype=torch.int32)
    z = torch.empty_like(g)
    for _ in range(3):
        launch(gram, n, 1, src, g)
        launch(poly, n, 1, g, z)
        launch(apply, n, 1, src if down else z, z if down else src, dst)
        src, dst = dst, src
    return src.view(torch.bfloat16)


class Switch:
    def __init__(self, arm, rates, short):
        self.arm, self.rates, self.short = arm, rates, short
        self.steps = 0
        self.records = []

    @torch.no_grad()
    def replay(self):
        self.steps += 1
        arm = self.arm
        if self.steps > 2:
            arm.graphs[2].replay()
            return
        opt = arm.opt
        masters = adam.weights(opt)
        moment = (
            [a.m for a in opt.banks] if isinstance(opt, adam.base.Update) else opt.first
        )
        grads = arm.values[2:4]
        clip = probe.clip_factor(grads)
        first = self.steps == 1 and self.short
        if self.steps == 1:
            assert all(torch.count_nonzero(m).item() == 0 for m in moment)
        before = [w.clone() for w in masters]
        expected = []
        for i, (w, g, m) in enumerate(zip(masters, grads, moment, strict=True)):
            paths = probe.path(g, m, clip, bool(i))
            delta = exact.normalized(paths[2 if first else -1]).view_as(w)
            expected.append(torch.add(w * opt.rates[0], delta, alpha=-exact.LR))
        if first:
            with patch.object(kernel, "direction", three):
                norm = kernel.update(arm, self.rates)
            arm.norm.copy_(norm)
        else:
            arm.graphs[2].replay()
        updates = []
        for w, pred, old in zip(masters, expected, before, strict=True):
            assert torch.equal(w, pred)
            updates.append(
                (w - old * opt.rates[0]).view(-1, 65536).square().mean(1).sqrt()
            )
        rms = torch.cat(updates)
        assert (rms - 6e-5).abs().max() < 1e-9
        self.records.append(
            {
                "step": self.steps,
                "iterations": 3 if first else 5,
                "rms": [len(rms), rms.min().item(), rms.max().item()],
                "grads": adam.job.digest(grads),
                "moment": adam.job.digest(moment),
                "before": adam.job.digest(before),
                "after": adam.job.digest(masters),
            }
        )


def train(tokens, seed, arms, tensors, key, short):
    early = {}
    evaluator = adam.job.evaluate
    count = 0

    def observe(model, batch):
        nonlocal count
        if torch.is_grad_enabled():
            if count in EARLY:
                early[str(count)] = adam.evaluate(model, tensors[1])
            count += 1
        return evaluator(model, batch)

    group = []
    checks = []
    for work, arm, rates in arms:
        check = Switch(arm, rates, short)
        group.append((work, replace(arm, graphs=(*arm.graphs[:2], check))))
        checks.append(check)
    end = adam.STEPS if short else 100
    with patch.object(adam.job, "evaluate", observe):
        result = adam.train(tokens, seed, group, *tensors, end, key)
    assert count == end and all(c.steps == end for c in checks)
    assert list(early) == list(map(str, EARLY))
    return result, {"early": early, "checks": [c.records for c in checks]}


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
    graphs = {
        k: [(work, *kernel.bind(arm)) for work, arm in arms[k]] for k in exact.MODES
    }
    adam.corpus.control.write(out / "setup.json", config)
    for n, seed in enumerate(adam.SEEDS):
        baseline = exact.parent.load(exact.ROOT / str(tokens) / f"{seed}.json")
        arrays = adam.data(seed, tokens, adam.STEPS)
        hashes = [adam.corpus.digest(x) for x in arrays]
        assert hashes == baseline["hashes"]
        tensors = [torch.as_tensor(a.astype("int64"), device="cuda") for a in arrays]
        for key in exact.MODES[::-1] if (n + idx) % 2 else exact.MODES:
            ref = baseline[key]
            control, a = train(tokens, seed, graphs[key], tensors, key, False)
            assert control == dict(
                ref, history=ref["history"][:100], records=ref["records"][:1]
            )
            result, b = train(tokens, seed, graphs[key], tensors, key, True)
            assert (
                result["history"][0] == ref["history"][0]
                and result["init"] == ref["init"]
            )
            assert all(
                x["rng"] == y["rng"]
                for x, y in zip(result["records"], ref["records"], strict=True)
            )
            for u, v in zip(a["checks"], b["checks"], strict=True):
                assert all(u[0][k] == v[0][k] for k in ("before", "grads", "moment"))
                assert u[0]["after"] != v[0]["after"]
            adam.corpus.control.write(
                out / f"{key}_{seed}.json",
                {
                    "seed": seed,
                    "mode": key,
                    "hashes": hashes,
                    "control": control,
                    "trial": result,
                    "five": a,
                    "startup": b,
                },
            )
            print("saved", tokens, key, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.folder, args.tokens)
