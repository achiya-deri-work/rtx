"""Rebuild the private-stage and native pack screens and held-out D512 pairs."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from .report_projection_registers import audit, write
from .report_projection_slots import ROOT as SLOTS
from .report_projection_slots import name

ROOT = SLOTS.parent / "static"


def rebuild(root=ROOT, output=ROOT):
    cards = set()
    ranked = []
    comparisons = []
    codes = json.loads((root / "codes0.json").read_bytes())
    assert codes["copies"] == 8 and len(codes["us"]) == 35
    assert all(len(ts) == 24 for ts in codes["us"].values())
    for gpu in (0, 1):
        paired = json.loads((root / f"paired{gpu}.json").read_bytes())
        cards.add(paired["uuid"])
        assert paired["reverse"] == bool(gpu)
        assert set(paired["results"]) == set(paired["choice"]) == {"1", "8"}
        assert paired["base"] == [2, 12, 0, 4]
        for label, count, control in (
            ("static", 13, "2_2_0"),
            ("lanes", 33, "2_12_0_4"),
        ):
            path = root / f"{label}{gpu}.json"
            data = json.loads(path.read_bytes())
            assert data["device"] == paired["uuid"]
            assert all(data[f] == paired[f] for f in ("reverse", "cutlass", "torch"))
            assert data["seconds"] >= data["setup"] > 0 and data["peak"] > 0
            if label == "lanes":
                assert paired["screen"] == sha256(path.read_bytes()).hexdigest()
                assert data["source"] == paired["source"]
                if gpu == 0:
                    assert (
                        data["device"] == codes["device"]
                        and data["torch"] == codes["torch"]
                    )
                    assert all(
                        data["source"][k] == v for k, v in codes["source"].items()
                    )
                assert codes["us"].keys() >= data["us"]["1_1"].keys()
            for n in (1, 8):
                field = data["us"][f"{n}_1"]
                assert control in field and len(field) == count
                assert all(
                    len(rows) == 16
                    and all(
                        len(r) == 2 and all(isfinite(t) and t > 0 for t in r)
                        for r in rows
                    )
                    for rows in field.values()
                )
                order = sorted(
                    field, key=lambda k, field=field: median(t[0] for t in field[k])
                )
                if label == "lanes":
                    assert name(paired["choice"][str(n)]) == order[0]
                for rank, k in enumerate(order, 1):
                    ranked.append(
                        {
                            "gpu": gpu,
                            "study": label,
                            "calls": n,
                            "rank": rank,
                            "config": k,
                            "control": int(k == control),
                            "fwd_us": median(t[0] for t in field[k]),
                            "bwd_us": median(t[1] for t in field[k]),
                        }
                    )
        for n in (1, 8):
            rows = paired["results"][str(n)]
            assert set(rows) == {"mx", "mx_control", "serial"}
            for k, r in rows.items():
                assert r["replays_per_sample"] == 12
                info = {
                    "gpu": gpu,
                    "calls": n,
                    "base": "warp" if k == "serial" else "mx",
                    "candidate": "warp" if k == "mx_control" else "selected",
                }
                comparisons.append(audit(info, r, paired["reverse"]))
    assert len(cards) == 2
    write(output / "screens.csv", ranked)
    write(output / "paired.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    rebuild(args.root, args.root)
