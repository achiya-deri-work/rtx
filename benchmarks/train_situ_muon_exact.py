"""Test direct per-matrix RMS normalization on both E32 expert precisions."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from rtx.kernels.expert_muon import FullMomentum
from rtx.kernels.mxfp8_saved import launch

from . import measure_situ_muon_rms as study
from .situ_h128_muon import Schedule, solve

ROOT = study.ROOT / "exact"
adam, parent = study.adam, study.parent
MODES = ("selected", "mx")
LR = 3e-4


def sources(idx):
    return {
        "parent": parent.sources(idx),
        "extra": {
            str(p): adam.layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/measure_situ_muon_rms.py"),
                Path("benchmarks/train_situ_muon_exact.py"),
                ROOT / "protocol.md",
            )
        },
    }


def normalized(direction):
    """One RMS per physical down or per logical gate and up, in FP32."""
    d = direction.float()
    rms = d.square().mean(dim=(-1, -2), keepdim=True).sqrt()
    return d * (0.2 / torch.where(rms == 0, 1.0, rms))


@torch.no_grad()
def apply(arm, unit, exact):
    opt = arm.opt
    grads = arm.values[2:4]
    norm = torch.linalg.vector_norm(
        torch.stack(torch._foreach_norm(list(grads), 2, dtype=torch.float32))
    )
    clip = (1 / (norm + 1e-6)).clamp(max=1)
    opt.step.add_(1)
    nv = isinstance(opt, adam.base.Update)
    for i, (master, g) in enumerate(zip(adam.weights(opt), grads, strict=True)):
        momentum = opt.banks[i].m if nv else opt.first[i]
        look = torch.empty_like(g)
        launch(FullMomentum(), g.numel(), 1, momentum, g, clip, look)
        shape = (-1, 128, 512) if i == 0 else (-1, 512, 128)
        # Use the existing solver as a pure direction operator, without
        # changing its rounding or Nesterov input.
        tmp = torch.zeros_like(master)
        direction = torch.empty_like(g)
        solve(
            look.view(shape), tmp, direction, None, unit, schedule=Schedule(gram_k=32)
        )
        master.mul_(opt.rates[0])
        if exact:
            master.add_(normalized(direction.view(shape)).view_as(master), alpha=-LR)
        else:
            master.addcmul_(tmp, opt.rates[1])
        if nv:
            bank = opt.banks[i]
            value = master.bfloat16()
            torch.mul(bank.next, 1 / 768, out=bank.outer)
            bank.next.copy_(value.abs().amax().float().clamp_min(1e-20))
            bank.violation.bitwise_or_((~(bank.next <= bank.outer * 1792)).int())
            bank.encode(value)
        else:
            opt.params[i].copy_(master)
    return norm


def bind(arm, exact):
    unit = arm.opt.rates.new_tensor([0.0, 1.0])
    # Training restores parameters, moments and step after capture.
    for _ in range(2):
        apply(arm, unit, exact)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        norm = apply(arm, unit, exact)
    return replace(arm, graphs=(*arm.graphs[:2], graph), norm=norm), unit


def run(tokens, folder):
    src = parent.ROOT / str(tokens)
    idx = 5 if tokens == 4096 else 0
    meta = parent.load(src / "setup.json")
    assert meta["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert meta["sources"] == parent.sources(idx) and meta["torch"] == str(
        torch.__version__
    )
    out = folder / str(tokens)
    out.mkdir(parents=True, exist_ok=False)
    arms = study.capture.graphs(idx, meta)
    config = {k: meta[k] for k in ("device", "torch", "tokens")}
    config["sources"] = sources(idx)
    config["plans"] = [r["winner"] for r in meta["setup"]]
    graphs = {}
    alive = []
    for exact in (False, True):
        for key in MODES:
            group = []
            for work, arm in arms[key]:
                trial, unit = bind(arm, exact)
                alive.append(unit)
                group.append((work, trial))
            graphs[exact, key] = group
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
            for key in MODES:
                control = adam.train(
                    tokens, seed, graphs[False, key], *tensors, 100, "check_" + key
                )
                assert control == dict(
                    ref[key],
                    history=ref[key]["history"][:100],
                    records=ref[key]["records"][:1],
                ), key
                config[key] = control
            adam.corpus.control.write(out / "setup.json", config)
        for key in MODES[::-1] if (n + idx) % 2 else MODES:
            probes = []
            group = []
            for layer, (work, arm) in enumerate(graphs[True, key]):
                probe = study.Measure(arm, layer, probes)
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
            values = torch.cat([r[:, 2] for _, _, _, r in probes])
            assert (values - LR * 0.2).abs().max().item() < 1e-9
            row["probes"][key] = [len(values), values.min().item(), values.max().item()]
        adam.corpus.control.write(out / f"{seed}.json", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.tokens, args.out)
