"""Regenerate D512 compact projection tables from paired samples and trace nodes."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .report_projection_registers import ROOT as REGISTER_ROOT
from .report_projection_registers import audit, write

ROOT = REGISTER_ROOT.parent / "compact"
NAMES = {"mx": "mx", "serial": "original", "early": "compact"}


def summarize_nodes(rows, order, gpu, names):
    for i, (arm, n) in enumerate(order):
        sample = rows[i * 64 : (i + 1) * 64]
        for j, r in enumerate(sample):
            assert (r["arm"], int(r["depth"]), int(r["call"])) == (arm, n, j)
            assert int(r["boundary"]) == int(j % n == n - 1)
            assert bool(r["next_gap"]) == (j < 63)
            assert min(int(r[k]) for k in ("pack", "gemm", "span")) > 0
            assert int(r["span"]) == sum(int(r[k]) for k in ("pack", "gap", "gemm"))
        v = {"gpu": gpu, "calls": n, "arm": names[arm]}
        for k in ("pack", "gap", "gemm", "span"):
            v[k + "_ns"] = median(int(r[k]) for r in sample)
        for flag, name in (("0", "internal"), ("1", "replay")):
            gaps = [int(r["next_gap"]) for r in sample[:-1] if r["boundary"] == flag]
            assert len(gaps) == (64 // n - 1 if flag == "1" else 64 - 64 // n)
            v[name + "_gap_ns"] = median(gaps) if gaps else ""
        for key in (
            "pack_threads",
            "pack_regs",
            "math_threads",
            "math_regs",
            "math_smem",
        ):
            unique = {int(r[key]) for r in sample}
            assert len(unique) == 1
            v[key] = unique.pop()
        yield v


def collect(root, out):
    pairs, spans, screens = [], [], []
    cards = set()
    for gpu in (0, 1):

        def load(name, gpu=gpu):
            return json.loads((root / f"{name}{gpu}.json").read_bytes())

        depth, trace = load("bitdepth"), load("bittrace")
        for key in ("uuid", "torch", "cutlass", "reverse", "choice", "source"):
            assert depth[key] == trace[key]
        assert depth["reverse"] == bool(gpu)
        cards.add(depth["uuid"])
        for tag, count in (("bits", 18), ("compact", 60), ("regcap", 15)):
            data = load(tag)
            assert data["device"] == depth["uuid"] and data["torch"] == depth["torch"]
            assert len(data["us"]) == count + 2 and data["copies"] == 8
            for key, times in data["us"].items():
                assert len(times) == 24 and all(isfinite(t) and t > 0 for t in times)
                screens.append(
                    {"gpu": gpu, "study": tag, "plan": key, "median_us": median(times)}
                )
            if tag == "compact":
                best = min(data["us"], key=lambda k, data=data: median(data["us"][k]))
                assert best == "_".join(map(str, depth["choice"]))
        assert set(depth["results"]) == {"1", "8"}
        for count, records in depth["results"].items():
            assert set(records) == {"serial", "mx", "mx_control"}
            for name, record in records.items():
                assert record["replays_per_sample"] == 12
                pairs.append(
                    audit(
                        {
                            "gpu": gpu,
                            "calls": int(count),
                            "base": "original" if name == "serial" else "mx",
                            "candidate": "original"
                            if name == "mx_control"
                            else "compact",
                        },
                        record,
                        bool(gpu),
                    )
                )
        with (root / f"bittrace{gpu}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 384
        assert sorted(trace["order"]) == sorted(
            [key, n] for key in NAMES for n in (1, 8)
        )
        spans.extend(summarize_nodes(rows, trace["order"], gpu, NAMES))
    assert len(cards) == 2
    for key, rows in (("paired", pairs), ("nodes", spans), ("screens", screens)):
        write(out / (key + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    collect(args.root, args.root)
