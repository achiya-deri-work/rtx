"""Replay exact-normalization E32 runs with the CuTe optimizer graph."""

import argparse
from pathlib import Path

import torch

from . import situ_muon_rms as kernel

exact = kernel.exact
adam = kernel.adam
ROOT = exact.ROOT.parent / "cute"


def sources(idx):
    return {
        "parent": exact.sources(idx),
        "extra": {
            str(p): adam.layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/train_situ_muon_rms.py"),
                Path("benchmarks/situ_muon_rms.py"),
                Path("rtx/kernels/expert_muon_rms.py"),
                Path("benchmarks/situ_adam_pack.py"),
                Path("benchmarks/situ_muon_pack.py"),
                ROOT / "protocol.md",
            )
        },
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
    out = folder / str(tokens)
    out.mkdir(parents=True, exist_ok=False)
    arms = exact.study.capture.graphs(idx, meta)
    config = {k: prior[k] for k in ("device", "torch", "tokens", "plans")}
    assert config["plans"] == [v["winner"] for v in meta["setup"]]
    config["sources"] = sources(idx)
    graphs = {k: [] for k in exact.MODES}
    alive = []
    for key in exact.MODES:
        for work, arm in arms[key]:
            bound, rates = kernel.bind(arm)
            alive.append(rates)
            graphs[key].append((work, bound))
    adam.corpus.control.write(out / "setup.json", config)
    for n, seed in enumerate(adam.SEEDS):
        ref = exact.parent.load(exact.ROOT / str(tokens) / f"{seed}.json")
        arrays = adam.data(seed, tokens, adam.STEPS)
        hashes = [adam.corpus.digest(t) for t in arrays]
        assert hashes == ref["hashes"]
        tensors = [torch.as_tensor(a.astype("int64"), device="cuda") for a in arrays]
        row = {"seed": seed, "hashes": hashes}
        for key in exact.MODES[::-1] if (n + idx) % 2 else exact.MODES:
            trial = adam.train(tokens, seed, graphs[key], *tensors, adam.STEPS, key)
            if trial != ref[key]:
                adam.corpus.control.write(out / f"mismatch_{seed}_{key}.json", trial)
                raise AssertionError((seed, key, "training mismatch"))
            row[key] = trial
        adam.corpus.control.write(out / f"{seed}.json", row)
        print("exact", tokens, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.folder, args.tokens)
