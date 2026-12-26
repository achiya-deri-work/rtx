"""Match total routed Muon step RMS without equalizing individual matrices."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from . import train_situ_muon_exact as exact

ROOT = exact.ROOT.parent / "global"
adam, parent = exact.adam, exact.parent


def sources(idx):
    return {
        "exact": exact.sources(idx),
        "extra": {
            str(p): adam.layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/train_situ_muon_global.py"),
                ROOT / "protocol.md",
            )
        },
    }


def shared_scale(directions):
    # Count elements, since the gate/up bank is twice the size of down.
    n = sum(d.numel() for d in directions)
    rms = (torch.stack([d.float().square().sum() for d in directions]).sum() / n).sqrt()
    return 0.2 / torch.where(rms == 0, 1.0, rms)


@torch.no_grad()
def apply(group, unit, shared):
    norms, pending = [], []
    for _, arm in group:
        opt = arm.opt
        grads = arm.values[2:4]
        norm = torch.linalg.vector_norm(
            torch.stack(torch._foreach_norm(list(grads), 2, dtype=torch.float32))
        )
        norms.append(norm)
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        opt.step.add_(1)
        nv = isinstance(opt, adam.base.Update)
        for i, (master, g) in enumerate(zip(adam.weights(opt), grads, strict=True)):
            momentum = opt.banks[i].m if nv else opt.first[i]
            look = torch.empty_like(g)
            exact.launch(exact.FullMomentum(), g.numel(), 1, momentum, g, clip, look)
            shape = (-1, 128, 512) if i == 0 else (-1, 512, 128)
            direction = torch.empty_like(g)
            exact.solve(
                look.view(shape),
                torch.zeros_like(master),
                direction,
                None,
                unit,
                schedule=exact.Schedule(gram_k=32),
            )
            pending.append((opt, i, master, direction.view(shape)))
    if shared:
        scale = shared_scale([d for _, _, _, d in pending])
    for opt, i, master, d in pending:
        delta = d.float() * scale if shared else exact.normalized(d)
        master.mul_(opt.rates[0]).add_(delta.view_as(master), alpha=-exact.LR)
        if isinstance(opt, adam.base.Update):
            bank = opt.banks[i]
            value = master.bfloat16()
            torch.mul(bank.next, 1 / 768, out=bank.outer)
            bank.next.copy_(value.abs().amax().float().clamp_min(1e-20))
            bank.violation.bitwise_or_((~(bank.next <= bank.outer * 1792)).int())
            bank.encode(value)
        else:
            opt.params[i].copy_(master)
    return norms


class GroupStep:
    """All backward graphs finish before the first optimizer replay."""

    def __init__(self, group, shared):
        self.unit = group[0][1].opt.rates.new_tensor([0.0, 1.0])
        self.masters = [
            (m, arm.opt.rates[0]) for _, arm in group for m in adam.weights(arm.opt)
        ]
        for _ in range(2):
            apply(group, self.unit, shared)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.norms = apply(group, self.unit, shared)
        self.reset()

    def reset(self):
        self.step, self.probes = 0, {}

    @torch.no_grad()
    def replay(self):
        self.step += 1
        if self.step not in exact.study.STEPS:
            self.graph.replay()
            return
        before = [m * decay for m, decay in self.masters]
        self.graph.replay()
        # Each contiguous gate, up or down contains 128*512 elements.
        squares = torch.cat(
            [
                (m - old).view(-1, 128 * 512).square().mean(1)
                for (m, _), old in zip(self.masters, before, strict=True)
            ]
        )
        assert squares.numel() == 576
        self.probes[str(self.step)] = squares.sqrt()


class AlreadyUpdated:
    def replay(self):
        pass


def bind(group, shared):
    step = GroupStep(group, shared)
    return step, [
        (
            work,
            replace(
                arm,
                graphs=(*arm.graphs[:2], step if i == 0 else AlreadyUpdated()),
                norm=step.norms[i],
            ),
        )
        for i, (work, arm) in enumerate(group)
    ]


def run(tokens, folder):
    src = exact.ROOT / str(tokens)
    idx = 5 if tokens == 4096 else 0
    meta = parent.load(parent.ROOT / str(tokens) / "setup.json")
    prior = parent.load(src / "setup.json")
    assert meta["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert prior["sources"] == exact.sources(idx) and meta["torch"] == str(
        torch.__version__
    )
    out = folder / str(tokens)
    out.mkdir(parents=True, exist_ok=False)
    arms = exact.study.capture.graphs(idx, meta)
    config = {k: meta[k] for k in ("device", "torch", "tokens")}
    config["sources"] = sources(idx)
    config["plans"] = [r["winner"] for r in meta["setup"]]
    assert config["plans"] == prior["plans"]
    graphs = {
        (shared, key): bind(arms[key], shared)
        for shared in (False, True)
        for key in exact.MODES
    }
    for n, seed in enumerate(adam.SEEDS):
        arrays = adam.data(seed, tokens, adam.STEPS)
        ref = parent.load(src / f"{seed}.json")
        tensors = [torch.as_tensor(a.astype("int64"), device="cuda") for a in arrays]
        row = {
            "seed": seed,
            "hashes": [adam.corpus.digest(t) for t in arrays],
            "probes": {},
        }
        assert row["hashes"] == ref["hashes"]
        if n == 0:
            for key in exact.MODES:
                control = adam.train(
                    tokens, seed, graphs[False, key][1], *tensors, 100, "check_" + key
                )
                assert control == dict(
                    ref[key],
                    history=ref[key]["history"][:100],
                    records=ref[key]["records"][:1],
                ), key
                config[key] = control
            adam.corpus.control.write(out / "setup.json", config)
        for key in exact.MODES[::-1] if (n + idx) % 2 else exact.MODES:
            step, group = graphs[True, key]
            step.reset()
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
            values = torch.stack(list(step.probes.values()))
            assert (
                values.square().mean(1).sqrt() - exact.LR * 0.2
            ).abs().max().item() < 1e-9
            row["probes"][key] = {s: v.tolist() for s, v in step.probes.items()}
        adam.corpus.control.write(out / f"{seed}.json", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.tokens, args.out)
