"""Check fresh-process prefill records and regenerate the paired timing table."""

import argparse
import csv
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

from .report_trained_moe_prefill import paired


def read(root, name, *, tokens=(128, 512, 4096, 8192)):
    raw = (root / f"{name}.cold.json").read_bytes()
    cold = json.loads(raw)
    timed = json.loads((root / f"{name}.timed.json").read_bytes())
    if timed["cold_hash"] != sha256(raw).hexdigest() or any(
        cold[k] != timed[k] for k in cold if k != "modes"
    ):
        raise ValueError("Restart metadata or journal mismatch")
    for mode, data in cold["modes"].items():
        hot = timed["modes"][mode]
        if hot.get("plans") != data.get("plans") or hot["bytes"] != data["bytes"]:
            raise ValueError("Restart changed plan or model size")
        for n, rec in data["calls"].items():
            if rec["hash"] != hot["calls"][n]["hash"]:
                raise ValueError("Restart changed eager logits")
    expected = set(product(tokens, ("mx", "bf16")))
    for trial in timed["timings"]:
        n = trial["tokens"]
        expected.remove((n, trial["other"]))
        rec = timed["captures"][str(n)]
        if len(set(rec["inputs"])) != len(rec["inputs"]) or len(rec["inputs"]) < 2:
            raise ValueError("Insufficient distinct inputs")
        s = rec["scores"]
        nv, other = s["nv"], s[trial["other"]]
        if nv["targets"] != other["targets"]:
            raise ValueError("Target count mismatch")
        yield dict(
            record=name,
            **paired(trial, bool(timed["board"])),
            targets=nv["targets"],
            loss_delta=nv["loss"] - other["loss"],
            accuracy_pp=100 * (nv["accuracy"] - other["accuracy"]),
        )
    if expected:
        raise ValueError("Incomplete measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    rows = [r for name in ("e128a0", "e128a1", "densea1") for r in read(root, name)]
    with (root / "paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
