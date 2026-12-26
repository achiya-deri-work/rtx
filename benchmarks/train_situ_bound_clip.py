"""Matched E32 expert Muon with a post-warmup non-expert clipping intervention."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_situ_bound_muon as parent

adam = parent.adam
ROOT = parent.ROOT / "clip"
WARM = 100
LIMIT = 1.5
KEYS = ("selected", "mx")
FAMILIES = ("embedding", "norms", "qkv", "out", "router", "shared")


def sources(idx):
    return {
        "parent": parent.sources(idx),
        "experiment": {
            str(p): parent.layer.writers.tuned.signature(p)
            for p in (Path("benchmarks/train_situ_bound_clip.py"), ROOT / "protocol.md")
        },
    }


def family(name):
    if name.startswith(("embed_tokens.", "lm_head.")):
        return "embedding"
    if ".router." in name:
        return "router"
    if "norm" in name:
        return "norms"
    if ".mlp.shared_" in name:
        return "shared"
    if ".self_attn.qkv_proj." in name:
        return "qkv"
    if ".self_attn.out_proj." in name:
        return "out"
    raise ValueError(name)


def limit(step):
    return 1.0 if step <= WARM else LIMIT


def unchanged_steps(history):
    # History contains the loss and pre-clip norms of the current step. Its
    # gradient affects the next prediction only after the optimizer update.
    return next(
        (i for i, h in enumerate(history, 1) if i > WARM and h[2] + 1e-6 > 1),
        len(history),
    )


def graphs(idx, setup):
    tr = parent.layer.writers.screen.trace.transfer
    specs = tr.plans(idx)
    plans = {parent.label(p): p for p in parent.workload(setup["tokens"]).candidates()}
    result = {k: [] for k in KEYS}
    for n, row in enumerate(setup["setup"]):
        work = parent.base.pub.inputs(tr.CASES[idx])
        ref = parent.base.pub.oracle(*work)
        plan = plans[row["winner"]]
        torch.manual_seed(708)
        nv = parent.muon.build(plan, specs, work, ref)
        mx = parent.base.build("mx", specs, work, ref, muon=True)
        assert mx.opt.optimizer == "cute" and nv.opt.muon
        result["selected"].append((work, nv))
        result["mx"].append((work, mx))
        print("bound", n, parent.label(plan), flush=True)
    return result


def trial(tokens, seed, arms, tensors, key, control):
    original = adam.build
    clip = torch.nn.utils.clip_grad_norm_
    names = []
    logs = []

    def build(*args):
        model = original(*args)
        names.extend(name for name, p in model.named_parameters() if p.requires_grad)
        assert {family(name) for name in names} == set(FAMILIES)
        return model

    def measure(masters, max_norm):
        assert max_norm == 1.0 and len(masters) == len(names)
        logs.append(
            torch.stack(
                torch._foreach_norm([p.grad for p in masters], 2, dtype=torch.float32)
            )
        )
        return clip(masters, limit(len(logs)))

    with (
        patch.object(adam, "build", build),
        patch.object(torch.nn.utils, "clip_grad_norm_", measure),
    ):
        run = adam.train(tokens, seed, arms, *tensors, adam.STEPS, key)
    assert run["init"] == control["init"] and run["records"][0] == control["records"][0]
    n = unchanged_steps(control["history"])
    assert run["history"][:n] == control["history"][:n]
    assert all(
        r["rng"] == c["rng"]
        for r, c in zip(run["records"], control["records"], strict=True)
    )
    assert len(logs) == adam.STEPS
    squares = torch.stack(logs).double().square().cpu()
    expected = torch.tensor([h[2] for h in run["history"]], dtype=torch.float64)
    torch.testing.assert_close(squares.sum(1).sqrt(), expected, atol=1e-7, rtol=1e-5)
    groups = {
        f: [i for i, name in enumerate(names) if family(name) == f] for f in FAMILIES
    }
    run.update(
        first_clip=n,
        groups={k: [names[i] for i in v] for k, v in groups.items()},
        squared={k: squares[:, v].sum(1).tolist() for k, v in groups.items()},
    )
    return run


def run(tokens, out):
    idx = 5 if tokens == 4096 else 0
    src = parent.ROOT / str(tokens)
    setup = parent.load(src / "setup.json")
    assert setup["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert setup["sources"] == parent.sources(idx) and setup["torch"] == str(
        torch.__version__
    )
    out = out / str(tokens)
    out.mkdir(exist_ok=False, parents=True)
    arms = graphs(idx, setup)
    adam.corpus.control.write(
        out / "setup.json",
        {
            "tokens": tokens,
            "device": setup["device"],
            "torch": setup["torch"],
            "sources": sources(idx),
            "limit": LIMIT,
            "warm": WARM,
            "plans": [r["winner"] for r in setup["setup"]],
        },
    )
    for i, seed in enumerate(adam.SEEDS):
        arrays = adam.data(seed, tokens, adam.STEPS)
        tensors = [torch.as_tensor(x.astype("int64"), device="cuda") for x in arrays]
        ref = parent.load(src / f"{seed}.json")
        row = {"seed": seed, "hashes": [adam.corpus.digest(x) for x in arrays]}
        assert row["hashes"] == ref["hashes"]
        for k in KEYS[::-1] if (i + int(idx == 0)) % 2 else KEYS:
            row[k] = trial(tokens, seed, arms[k], tensors, k, ref[k])
        adam.corpus.control.write(out / f"{seed}.json", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    a = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.tokens, a.folder)
