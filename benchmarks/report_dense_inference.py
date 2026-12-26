"""Verify the two frozen bidirectional dense comparisons and paired inference tables."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .report_e32_stack import ORDERS
from .report_e32_traces import write
from .report_masked_dense import ROOT, SHAPES
from .report_qualified_prefill import read


def report(root, *, stack=None):
    rows = []
    for width, (_, depth) in SHAPES.items():
        archive = root / f"d{width}"
        folder = (stack / f"d{width}") if stack else archive
        opt = "muon" if stack else "adamw"
        raw = (archive / f"{opt}741.json").read_bytes()
        training = json.loads(raw)
        timed = json.loads((folder / "inference.timed.json").read_text())
        meta = timed["meta"]
        assert meta["log_sha256"] == sha256(raw).hexdigest()
        assert all(
            meta[k] == training[k]
            for k in (
                "init",
                "params",
                "steps",
                "seed",
                "validation",
                "recipe",
                "opt",
                "torch",
            )
        )
        assert meta["original"] == next(
            r["native"]
            for r in training["rows"]
            if r["step"] == 1500 and r["arm"] == "B"
        )
        assert len(bytes.fromhex(meta["weights"])) == 32
        if stack:
            bundle = root / ("stack" if width == 512 else "stack1024")
            hashes = json.loads((folder / "checkpoint.json").read_bytes())
            for key in ("adamw", "muon"):
                source = (bundle / f"{key}.json").read_bytes()
                info = hashes[key]
                assert info["source"] == sha256(source).hexdigest()
                assert (
                    info["state"] == json.loads(source)["restart"]["marks"][0]["state"]
                )
                result = (
                    timed
                    if key == "muon"
                    else json.loads((archive / "inference.timed.json").read_bytes())
                )
                assert result["meta"]["weights"] == info["weights"]
                assert result["meta"]["opt"] == key
        assert (
            timed["winners"]
            and timed["observations"]
            and timed["orders"] == list(ORDERS)
        )
        assert timed["gap"] == 4 and timed["replays"] == 16
        for mode in ("nv", "mx"):
            plans = timed["modes"][mode]["plans"]
            assert len(plans) == depth
            for block in plans:
                assert len(block) == (3 if mode == "nv" else 1)
                assert all(set(p) == {"128", "512", "4096", "8192"} for p in block)
        for record in read(folder, "inference"):
            n = record["tokens"]
            batch = timed["captures"][str(n)]
            assert len(batch["inputs"]) == 16
            scores = batch["scores"]
            assert all(
                0 < v["loss"] < float("inf")
                and 0 <= v["accuracy"] <= 1
                and len(v["cycle"]) == 64
                for v in scores.values()
            )
            expected = training["task"]["validation_targets"]
            assert (
                0 < record["targets"] < expected
                if n == 128
                else record["targets"] == expected
            )
            baseline = record["other"]
            rows.append(
                {
                    "width": width,
                    **record,
                    "nv_loss": scores["nv"]["loss"],
                    "ref_loss": scores[baseline]["loss"],
                    "nv_mib": timed["modes"]["nv"]["bytes"] / 2**20,
                    "ref_mib": timed["modes"][baseline]["bytes"] / 2**20,
                }
            )
    write((stack or root) / "inference.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    p.add_argument("--muon-stack", type=Path)
    a = p.parse_args()
    report(a.root, stack=a.muon_stack)
