"""Paired E128 training with per-matrix scaling only on routed expert weights."""

import argparse
import gc
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from . import situ_bank_finish, situ_h128_muon, situ_wide_rms
from . import train_situ_holdout as parent

ROOT = parent.ROOT / "rms"


def signatures():
    return {
        **parent.sources(),
        **{
            str(p): parent.control.signature(p)
            for p in (
                Path("benchmarks/train_situ_wide_rms.py"),
                Path("benchmarks/situ_wide_rms.py"),
                Path("benchmarks/situ_h128_muon.py"),
                Path("rtx/kernels/expert_muon_wide_rms.py"),
                Path("rtx/kernels/expert_muon_apply.py"),
                Path("rtx/kernels/expert_gram_sym.py"),
                Path("rtx/kernels/expert_muon.py"),
                ROOT / "protocol.md",
            )
        },
    }


def run(seed):
    original = parent.control.study.load(parent.ROOT / f"muon{seed}.json")
    assert original["sources"] == parent.sources()
    config = parent.control.configuration(
        "muon", parent.control.study.load(parent.control.REFERENCE)
    )
    assert config.schedules == (situ_h128_muon.Schedule(gram_k=32),) * 2
    seen = Counter()

    def counted(x, master, model, peaks, rates, *, schedule):
        seen[
            ("mx" if peaks is None else "nv")
            + ("_down" if x.shape[-1] == 128 else "_gu")
        ] += 1
        return situ_wide_rms.solve(x, master, model, peaks, rates, schedule=schedule)

    # Count both the grouped writer and the ordinary MXFP8 parameter captures.
    def packed(w, g, rates, clip):
        seen["nv_gu" if w.pack.gate else "nv_down"] += 1
        return situ_wide_rms.packed(w, g, rates, clip)

    with (
        patch.object(situ_h128_muon, "solve", counted),
        patch.object(situ_bank_finish, "muon_bank", packed),
    ):
        record = parent.run("muon", seed)
    for precision in ("mx", "nv"):
        assert seen[precision + "_gu"] == seen[precision + "_down"] >= 4
    assert all(
        record[k] == original[k]
        for k in ("seed", "opt", "init", "device", "torch", "hashes")
    )
    assert not record["repairs"]
    for key in ("packed", "baseline"):
        assert record["history"][key][0] == original["history"][key][0]
        assert record["history"][key][1:] != original["history"][key][1:]
    record["sources"] = signatures()
    record["captures"] = dict(seen)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, choices=parent.SEEDS, nargs="+", default=parent.SEEDS
    )
    args = p.parse_args()
    parent.control.settings()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            path = args.out / f"muon{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            print("start", seed, flush=True)
            data = run(seed)
            parent.control.write(path, data)
            print("saved", seed, flush=True)
            gc.collect()
