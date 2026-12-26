"""Isolate routed dW, dX and route gradients on the matched E32 Muon study."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from . import train_situ_bound_directions as cross

parent, adam = cross.parent, cross.adam
ROOT = parent.ROOT / "gradients"
KEYS = ("weight", "input", "route")


@dataclass
class Both:
    nv: object
    mx: object

    def replay(self):
        self.nv.replay()
        self.mx.replay()


def select(arms, key):
    if key not in (*KEYS, "none", "all"):
        raise ValueError("Expected one gradient or a control")
    result = []
    for (work, nv), (same, mx) in zip(arms["selected"], arms["mx"], strict=True):
        assert work is same
        dx, dw, dr = (
            mx if key in ("all", target) else nv
            for target in ("input", "weight", "route")
        )
        arm = replace(
            nv,
            graphs=(
                cross.Forward(nv, mx),
                Both(nv.graphs[1], mx.graphs[1]),
                cross.Update(nv, dw),
            ),
            values=(
                nv.values[0],
                dx.values[1],
                *dw.values[2:4],
                dr.values[4],
                *nv.values[5:],
            ),
        )
        result.append((work, arm))
    return result


def sources(idx):
    return {
        "cross": cross.sources(idx),
        "gradients": {
            str(p): parent.layer.writers.tuned.signature(p)
            for p in (Path(__file__), ROOT / "protocol.md")
        },
    }


def verify(run, nv, mx, key):
    assert run["init"] == nv["init"] == mx["init"]
    assert run["parameters"] == nv["parameters"] == mx["parameters"]
    first = run["history"][0]
    assert first[:2] == nv["history"][0][:2] == mx["history"][0][:2]
    # The last block has no changed downstream expert. Its expert dW
    # depends on this block's dW policy alone on the first update.
    target = mx if key in ("weight", "all") else nv
    assert first[-1] == target["history"][0][-1]
    control = key in ("none", "all")
    steps = 100 if control else adam.STEPS
    assert len(run["history"]) == steps
    assert len(run["records"]) == steps // 100
    for rec, ref in zip(run["records"], nv["records"][: steps // 100], strict=True):
        assert rec["step"] == ref["step"] and rec["rng"] == ref["rng"]
    if control:
        assert run["history"] == target["history"][:steps]
        expected = dict(target["records"][0], rng=nv["records"][0]["rng"])
        assert run["records"][0] == expected


def run(tokens, folder):
    idx = 5 if tokens == 4096 else 0
    base = parent.ROOT / str(tokens)
    src = cross.ROOT / str(tokens)
    meta = parent.load(base / "setup.json")
    prior = parent.load(src / "setup.json")
    assert (
        meta["device"]
        == prior["device"]
        == str(torch.cuda.get_device_properties(0).uuid)
    )
    assert prior["sources"] == cross.sources(idx) and meta["sources"] == parent.sources(
        idx
    )
    assert meta["torch"] == prior["torch"] == str(torch.__version__)
    assert prior["plans"] == [r["winner"] for r in meta["setup"]]
    out = folder / str(tokens)
    out.mkdir(parents=True, exist_ok=False)
    arms = cross.clip.graphs(idx, meta)
    setup = {
        **{k: prior[k] for k in ("tokens", "device", "torch", "plans")},
        "sources": sources(idx),
    }
    for n, seed in enumerate(adam.SEEDS):
        arrays = adam.data(seed, tokens, adam.STEPS)
        tensors = [torch.as_tensor(x.astype("int64"), device="cuda") for x in arrays]
        ref = parent.load(base / f"{seed}.json")
        mixed = parent.load(src / f"{seed}.json")
        row = {"seed": seed, "hashes": [adam.corpus.digest(t) for t in arrays]}
        assert ref["hashes"] == mixed["hashes"] == row["hashes"]

        def trial(key, steps, seed=seed, tensors=tensors, ref=ref, mixed=mixed):
            result = adam.train(tokens, seed, select(arms, key), *tensors, steps, key)
            verify(result, ref["selected"], mixed["nv_mx"], key)
            return result

        if n == 0:
            for key in ("none", "all"):
                setup[key] = trial(key, 100)
            adam.corpus.control.write(out / "setup.json", setup)
        order = KEYS[n:] + KEYS[:n]
        for key in order if idx else order[::-1]:
            row[key] = trial(key, adam.STEPS)
        adam.corpus.control.write(out / f"{seed}.json", row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokens", choices=(4096, 8192), type=int, required=True)
    args = parser.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.tokens, args.out)
