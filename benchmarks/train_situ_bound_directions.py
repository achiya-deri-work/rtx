"""Cross E32 routed outputs and surrogate backward paths on the same Muon masters."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from . import train_situ_bound_clip as clip

parent, adam = clip.parent, clip.adam
ROOT = parent.ROOT / "directions"
KEYS = ("mx_nv", "nv_mx")
CONTROL = {"nv": "selected", "mx": "mx"}


class Forward:
    def __init__(self, nv, mx):
        self.nv, self.mx = nv, mx

    @torch.no_grad()
    def replay(self):
        # Keep both sets of saved operands valid for the current assignment.
        # The MX graph reads BF16 banks; the NV graph reads published layouts.
        for p, w in zip(self.mx.opt.params, self.nv.opt.banks, strict=True):
            p.copy_(w.master)
        self.nv.graphs[0].replay()
        self.mx.graphs[0].replay()


class Update:
    def __init__(self, nv, backward):
        self.nv, self.backward = nv, backward

    @torch.no_grad()
    def replay(self):
        if self.backward is not self.nv:
            for dst, src in zip(
                self.nv.values[2:4], self.backward.values[2:4], strict=True
            ):
                dst.copy_(src)
        self.nv.graphs[2].replay()


def paired(arms, key):
    fwd, bwd = key.split("_")
    result = []
    for (work, nv), (same, mx) in zip(arms["selected"], arms["mx"], strict=True):
        assert work is same
        paths = {"nv": nv, "mx": mx}
        a, b = paths[fwd], paths[bwd]
        wrapper = replace(
            nv,
            graphs=(Forward(nv, mx), b.graphs[1], Update(nv, b)),
            values=(a.values[0], *b.values[1:5], *nv.values[5:]),
        )
        result.append((work, wrapper))
    return result


def sources(idx):
    return {
        "control": parent.sources(idx),
        "bridge": {
            str(p): parent.layer.writers.tuned.signature(p)
            for p in (
                Path(__file__),
                Path("benchmarks/train_situ_bound_clip.py"),
                ROOT / "protocol.md",
            )
        },
    }


def validate(result, controls, key):
    fwd, bwd = (controls[CONTROL[k]] for k in key.split("_"))
    assert result["init"] == fwd["init"] == bwd["init"]
    assert result["parameters"] == fwd["parameters"] == bwd["parameters"]
    assert result["history"][0][:2] == fwd["history"][0][:2]
    for r, b in zip(result["records"], bwd["records"]):
        assert r["step"] == b["step"] and r["rng"] == b["rng"]
    if fwd is bwd:
        assert result["history"] == fwd["history"][:100]
        actual, expected = result["records"][0], fwd["records"][0]
        # The MX parent stores different physical state (BF16 vs packed).
        for field in expected:
            if field != "state" or key == "nv_nv":
                assert actual[field] == expected[field], field


def run(tokens, folder):
    idx = 5 if tokens == 4096 else 0
    src = parent.ROOT / str(tokens)
    meta = parent.load(src / "setup.json")
    assert meta["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert meta["sources"] == parent.sources(idx) and meta["torch"] == str(
        torch.__version__
    )
    out = folder / str(tokens)
    out.mkdir(parents=True, exist_ok=False)
    arms = clip.graphs(idx, meta)
    setup = {
        "tokens": tokens,
        "device": meta["device"],
        "torch": meta["torch"],
        "sources": sources(idx),
        "plans": [r["winner"] for r in meta["setup"]],
    }
    for n, seed in enumerate(adam.SEEDS):
        arrays = adam.data(seed, tokens, adam.STEPS)
        tensors = [torch.as_tensor(x.astype("int64"), device="cuda") for x in arrays]
        control = parent.load(src / f"{seed}.json")
        row = {"seed": seed, "hashes": [adam.corpus.digest(t) for t in arrays]}
        assert row["hashes"] == control["hashes"]
        if not n:
            for key in ("mx_mx", "nv_nv"):
                check = adam.train(tokens, seed, paired(arms, key), *tensors, 100, key)
                validate(check, control, key)
                setup[key] = check
            adam.corpus.control.write(out / "setup.json", setup)
        for key in KEYS if (n + idx) % 2 else KEYS[::-1]:
            result = adam.train(
                tokens, seed, paired(arms, key), *tensors, adam.STEPS, key
            )
            validate(result, control, key)
            row[key] = result
        adam.corpus.control.write(out / f"{seed}.json", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.tokens, args.out)
