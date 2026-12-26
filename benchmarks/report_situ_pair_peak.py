"""Compare H128 phase timings without mixing fresh and prepared trials."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal"
WRITE = ROOT / "directional/writeback"
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def fresh(path, gpu):
    doc = json.loads(path.read_text())
    if (
        doc["weight_preparation"] != "fresh_square_in_forward"
        or doc["optimizer_included"] is not False
    ):
        raise ValueError("Expected dynamic square packing without optimizer")
    for case in doc["cases"]:
        e, c, k, d, h = case["shape"]
        if h != 128 or case["mx"]["family"] != "grouped_prepared":
            raise ValueError("Expected grouped H128 comparison")
        for base, pair in case["pairs"].items():
            labels = ("nv", base) if doc["reverse"] else (base, "nv")
            if pair["replays_per_sample"] != 16:
                raise ValueError("Expected 16 replays")
            for group, order in zip(pair["groups"], ORDERS, strict=True):
                if [s[0] for s in group] != [labels[int(x == "B")] for x in order]:
                    raise ValueError("Broken group order")
            for i, phase in enumerate(("forward", "backward", "fwd_bwd"), 1):
                ratios = [
                    median(s[i] for s in g if s[0] == base)
                    / median(s[i] for s in g if s[0] == "nv")
                    for g in pair["groups"]
                ]
                score = 1 / median(1 / r for r in ratios)
                if score != pair["speed"][i - 1]:
                    raise ValueError("Stale ratio")
                yield (
                    e,
                    e * c // k,
                    d,
                    k,
                    gpu,
                    "fresh_square",
                    doc["variant"],
                    base,
                    phase,
                    score,
                    min(ratios),
                    len(ratios),
                    str(path.relative_to(ROOT)),
                )


def prepared(path, experts, d, routes, optimizer):
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["control"] != "mx" or int(r.get("experts", experts)) != experts:
                continue
            if r["phase"] not in ("forward", "backward", "fwd_bwd", "total"):
                continue
            floor = (
                min(float(r[f"group{i}"]) for i in range(1, 5))
                if "group1" in r
                else float(r["weakest"])
            )
            yield (
                experts,
                int(r.get("tokens", 8192)),
                d,
                routes,
                int(r["device"]),
                optimizer + "_prepared",
                r.get("writer", "fused_dx"),
                "mx",
                r["phase"],
                float(r.get("paired", r.get("speedup"))),
                floor,
                4 if "group1" in r else 8,
                str(path.relative_to(ROOT)),
            )


def rows():
    for gpu in (0, 1):
        for stem in ("pch", "mixfull"):
            yield from fresh(ROOT / "pair_peak" / f"{stem}{gpu}.json", gpu)
    finish = WRITE / "transfer/finish"
    yield from prepared(
        finish / "backward/gate/floor/balanced.csv", 32, 512, 4, "adamw"
    )
    yield from prepared(finish / "timing.csv", 64, 1024, 8, "adamw")
    yield from prepared(WRITE / "muon/timing.csv", 128, 768, 4, "muon")


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "experts",
            "tokens",
            "channels",
            "routes",
            "gpu",
            "weights",
            "variant",
            "control",
            "phase",
            "speed",
            "weakest",
            "groups",
            "source",
        ]
    )
    out.writerows(rows())
