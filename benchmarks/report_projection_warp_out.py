"""Audit D512 warp-store pairs, screen choices and CUDA graph traces."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from .report_projection_compact import summarize_nodes
from .report_projection_registers import audit, write
from .report_projection_slots import ROOT as SLOTS
from .report_projection_slots import name

ROOT = SLOTS.parent / "warp_out"


def rebuild(root=ROOT, output=ROOT):
    cards = set()
    pairs, nodes, screens = [], [], []
    for gpu in (0, 1):

        def path(key, gpu=gpu):
            return root / f"{key}{gpu}.json"

        screen, paired, fixed, trace, runtime = [
            json.loads(path(k).read_bytes())
            for k in ("screen", "paired", "fixed", "trace", "runtime")
        ]
        assert (
            screen["device"]
            == paired["uuid"]
            == fixed["device"]
            == trace["device"]
            == runtime["uuid"]
        )
        cards.add(screen["device"])
        assert (
            screen["reverse"]
            == paired["reverse"]
            == runtime["reverse"]
            == bool(gpu)
            != fixed["reverse"]
        )
        assert (
            screen["torch"]
            == paired["torch"]
            == fixed["torch"]
            == trace["torch"]
            == runtime["torch"]
        )
        assert screen["source"] == paired["source"]
        assert fixed["sources"] == trace["sources"]
        assert sha256(path("screen").read_bytes()).hexdigest() == paired["screen"]
        assert screen["peak"] > 0 and screen["seconds"] >= screen["setup"] > 0
        assert runtime["tested"] == "pipe1_joint_12_1_warp_128_128_128_2_32_64_8_2_1_3"
        search = runtime["search"]
        assert (
            len(search["trials"]) == 12
            and search["trials"][3]["fwd"] == runtime["tested"]
        )
        assert all(t["status"] == "ok" for t in search["trials"])
        assert search["winner"] in {t["fwd"] for t in search["trials"]}
        assert (
            trace["plans"] == fixed["plans"]
            and fixed["plans"]["chosen"] == paired["choice"]["8"]
        )
        diag = fixed["diagnostic"]
        assert diag["repeats"] == 128 and diag["gap_s"] == 4
        assert len(diag["groups"]) == 4
        for n in (1, 8):
            field = screen["us"][f"{n}_1"]
            assert len(field) == 26 and all(len(ts) == 16 for ts in field.values())
            ranked = sorted(
                field, key=lambda key, field=field: median(x[0] for x in field[key])
            )
            assert name(paired["choice"][str(n)]) == ranked[0]
            for rank, k in enumerate(ranked, 1):
                screens.append(
                    {
                        "gpu": gpu,
                        "calls": n,
                        "plan": k,
                        "rank": rank,
                        "training_fwd_us": median(t[0] for t in field[k]),
                        "training_bwd_us": median(t[1] for t in field[k]),
                        "alone_fwd_us": median(t[0] for t in screen["us"][f"{n}_0"][k]),
                    }
                )
        for study, data in (("selected", paired), ("runtime", runtime)):
            assert set(data["results"]) == {"1", "8"}
            for calls, records in data["results"].items():
                assert set(records) == (
                    {"mx", "serial", "mx_control"}
                    if study == "selected"
                    else {"mx", "serial"}
                )
                control = "compact" if study == "selected" else "coop"
                for key, record in records.items():
                    assert record["replays_per_sample"] == 12
                    row = {
                        "gpu": gpu,
                        "study": study,
                        "calls": int(calls),
                        "base": control if key == "serial" else "mx",
                        "candidate": control if key == "mx_control" else "warp",
                    }
                    pairs.append(audit(row, record, data["reverse"]))
        assert set(fixed["pairs"]) == {
            "1_mx",
            "8_mx",
            "8_compact",
            "8_ring",
            "8_original_fit",
        }
        for key, record in fixed["pairs"].items():
            calls, base = key.split("_", 1)
            assert record["replays_per_sample"] == 12
            row = {
                "gpu": gpu,
                "study": "fixed",
                "calls": int(calls),
                "base": base,
                "candidate": "warp",
            }
            pairs.append(audit(row, record, fixed["reverse"]))
        with path("trace").with_suffix(".csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 512
        names = {
            "mx": "mx",
            "compact": "compact",
            "chosen": "warp",
            "original_fit": "original_fit",
        }
        nodes.extend(summarize_nodes(rows, trace["order"], gpu, names))
    assert len(cards) == 2
    for label, rows in (("paired", pairs), ("nodes", nodes), ("screens", screens)):
        write(output / f"{label}.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    rebuild(args.root, args.root)
