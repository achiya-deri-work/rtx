"""Replay the two ranking policies and audit paired projection timings."""

import argparse
import csv
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from benchmarks.archive_sources import same_revision

from .report_projection_compact import ROOT as PREVIOUS
from .report_projection_compact import summarize_nodes
from .report_projection_registers import audit, write

ROOT = PREVIOUS.parent / "slots"
NAMES = {"mx": "mx", "serial": "compact", "early": "independent"}
BASE = "2_2_2_64_64_2_ring"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def name(spec):
    return "_".join(map(str, spec))


def verify_screen(raw, live):
    assert raw["copies"] == 8 and raw["seconds"] > 0
    assert live["seconds"] >= live["setup"] > 0 and live["peak"] > 0
    assert set(live["us"]) == {"1_0", "1_1", "8_0", "8_1"}
    keys = live["us"]["1_0"].keys()
    assert len(keys) == 52 and BASE in keys
    assert set(raw["us"]) == set(keys) | {f"4_2_2_64_64_2_{s}_1" for s in (1, 2)}
    for values in raw["us"].values():
        assert len(values) == 24 and all(isfinite(t) and t > 0 for t in values)
    for k in keys:
        *info, mode = k.split("_")
        stripe, loaders, stages, m, n, slots = map(int, info)
        assert stripe in (1, 2) and loaders == 2 and stages in (2, 3)
        assert (m, n, slots) in (
            (64, 64, 2),
            (64, 64, 4),
            (128, 64, 2),
            (64, 128, 2),
            (128, 128, 1),
        )
        assert mode == "ring" or (
            mode in ("first", "independent") and m * n * slots == 16384
        )
    for case, arms in live["us"].items():
        assert arms.keys() == keys
        for times in arms.values():
            assert len(times) == 16
            for t in times:
                assert len(t) == 1 + int(case[-1]) and all(
                    isfinite(x) and x > 0 for x in t
                )


def ranking(raw, live, gpu):
    verify_screen(raw, live)
    for n in (1, 8):
        field = f"{n}_1"
        records = {}
        for k in live["us"][field]:
            v = {"gpu": gpu, "calls": n, "plan": k, "same_us": median(raw["us"][k])}
            for label, b in (("distinct", 0), ("training", 1)):
                samples = live["us"][f"{n}_{b}"][k]
                v[label + "_us"] = median(x[0] for x in samples)
            v["bwd_us"] = median(x[1] for x in live["us"][field][k])
            records[k] = v
        for metric in ("same", "distinct", "training"):
            order = sorted(
                records, key=lambda k, metric=metric: records[k][metric + "_us"]
            )
            for i, k in enumerate(order):
                records[k][metric + "_rank"] = i + 1
        yield from records.values()


def report(root=ROOT):
    cards = set()
    pairs, screen, nodes = [], [], []
    for gpu in (0, 1):

        def path(k, gpu=gpu):
            return root / f"{k}{gpu}.json"

        raw, live, pair, trace, final = [
            json.loads(path(k).read_bytes())
            for k in ("slots", "sltlive", "sltpair", "slttrace", "sltfinal")
        ]
        assert live["reverse"] == pair["reverse"] == trace["reverse"] == bool(gpu)
        assert final["reverse"] != bool(gpu)
        assert (
            raw["device"]
            == live["device"]
            == pair["uuid"]
            == trace["uuid"]
            == final["uuid"]
        )
        cards.add(pair["uuid"])
        for f in ("torch", "cutlass"):
            assert len({r[f] for r in (raw, live, pair, trace, final)}) == 1
        for doc in (raw, live, pair, trace, final):
            assert raw["source"].items() <= doc["source"].items()
            for file, h in doc["source"].items():
                assert Path(file).name == file
                folder = (
                    "rtx/kernels"
                    if file in ("pingpong.py", "eden_projection.py")
                    else "benchmarks"
                )
                assert same_revision(file, h, digest(Path(folder) / file))
        assert "probe_projection_slots.py" in raw["source"]
        assert "probe_projection_live_slots.py" in live["source"]
        assert "compare_projection_slots.py" in pair["source"]
        assert "compare_projection_live_slots.py" in final["source"]
        assert pair["screen"] == trace["screen"] == digest(path("slots"))
        assert final["screen"] == digest(path("sltlive"))
        assert name(pair["base"]) == name(final["base"]) == BASE
        assert trace["choice"] == pair["choice"] and pair["source"] == trace["source"]
        assert name(pair["choice"]) == min(
            raw["us"], key=lambda k, raw=raw: median(raw["us"][k])
        )
        for k in NAMES:
            t = pair["setup"][k]
            assert t["peak"] >= t["retained"] > 0 and t["seconds"] > 0
            assert t["calls"] == (0 if k == "mx" else 9)
        scores = list(ranking(raw, live, gpu))
        screen.extend(scores)
        for study, doc in (("same", pair), ("training", final)):
            assert set(doc["results"]) == {"1", "8"}
            for key, groups in doc["results"].items():
                n = int(key)
                choice = next(
                    r["plan"]
                    for r in scores
                    if r["calls"] == n and r[study + "_rank"] == 1
                )
                assert choice == name(
                    doc["choice"] if study == "same" else doc["choice"][key]
                )
                assert set(groups) == {"mx", "serial", "mx_control"}
                for k, record in groups.items():
                    assert record["replays_per_sample"] == 12
                    assert all(
                        len(g) == 8
                        and all(
                            len(t) == 4 and all(isfinite(x) and x > 0 for x in t[1:])
                            for t in g
                        )
                        for g in record["groups"]
                    )
                    for arm in ("mx", "nv"):
                        assert record["ms"][arm] == [
                            median(
                                t[i] for g in record["groups"] for t in g if t[0] == arm
                            )
                            for i in (1, 2, 3)
                        ]
                    pairs.append(
                        audit(
                            {
                                "gpu": gpu,
                                "study": study,
                                "calls": n,
                                "base": "compact" if k == "serial" else "mx",
                                "candidate": BASE if k == "mx_control" else choice,
                            },
                            record,
                            doc["reverse"],
                        )
                    )
        assert sorted(trace["order"]) == sorted([k, n] for k in NAMES for n in (1, 8))
        with path("slttrace").with_suffix(".csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 384
        for r in rows:
            if r["arm"] != "mx":
                assert (int(r["pack_grid"]), int(r["pack_threads"])) == (1536, 192)
                assert (int(r["math_grid"]), int(r["math_threads"])) == (128, 320)
                assert int(r["math_smem"]) == (54288 if r["arm"] == "serial" else 70672)
        nodes.extend(summarize_nodes(rows, trace["order"], gpu, NAMES))
    assert len(cards) == 2
    return {"screens": screen, "paired": pairs, "nodes": nodes}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    for k, rows in report(args.root).items():
        write(args.root / f"{k}.csv", rows)
