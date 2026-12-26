"""Recompute the D512 weight supply and activation-first comparisons offline."""

import json
from itertools import product
from math import isfinite
from statistics import median

from rtx.configs.projection_pipeline import FRONT_PACK

from .report_projection_turns import ROOT as TURNS
from .report_projection_turns import audit, name, screen_rows, write

ROOT = TURNS.parent / "xfirst"
PAIRS = {
    **{k: ["mx_" + k, "nv_" + k] for k in ("fresh", "ready", "refresh")},
    **{
        fmt + "_" + tag: [fmt + "_fresh", fmt + "_" + mode]
        for fmt in ("mx", "nv")
        for tag, mode in (("saved", "ready"), ("split", "refresh"))
    },
}


def validate_search(data):
    expected = {
        "mx": product((8, 4, 16), (6, 4), (4, 8)),
        "nv": product((4, 8), (7168, 4096, 6144, 6800, 7680, 8192), (4,)),
    }
    assert data["options"] == {k: list(map(list, v)) for k, v in expected.items()}
    assert set(data["us"]) == set(data["winner"]) == {"1", "8"}
    for n, samples in data["us"].items():
        assert set(samples) == {f"{k}_{i}" for k in expected for i in range(12)}
        assert all(
            len(v) == 16 and all(isfinite(x) and x > 0 for x in v)
            for v in samples.values()
        )
        for fmt in expected:
            order = sorted(
                range(12), key=lambda i, s=samples, k=fmt: median(s[f"{k}_{i}"])
            )
            assert order[0] == data["winner"][n][fmt]


def supply_rows(gpu, data):
    assert data["comparisons"] == PAIRS
    assert data["reverse"] == bool(gpu)
    assert data["nv"] == FRONT_PACK.key and data["mx"] == 1
    assert data["grad"] == {
        "dx": "coop_3",
        "dw": "64x64",
        "parallel": "dw_first",
        "prepack": False,
    }
    assert set(data["results"]) == {"1", "8"}
    tuned = "options" in data
    if tuned:
        validate_search(data)
    else:
        assert data["packed_bytes"] == {"mx": 270336, "nv": 147456}
        assert data["growth"] == 0 and data["x_only"] == [4, 7168, 4]
    for n, comparisons in data["results"].items():
        assert set(comparisons) == set(PAIRS)
        for k, r in comparisons.items():
            assert r["replays_per_sample"] == 12
            a, b = PAIRS[k]
            row = {
                "gpu": gpu,
                "calls": int(n),
                "study": "tuned" if tuned else "fixed",
                "comparison": k,
                "base": a,
                "candidate": b,
            }
            for fmt in ("mx", "nv"):
                row[fmt + "_plan"] = (
                    name(data["options"][fmt][data["winner"][n][fmt]])
                    if tuned
                    else "fixed"
                )
            result = audit(row, r, bool(gpu))
            if a[:2] == b[:2]:
                for phase in ("fwd", "bwd", "joint"):
                    result[phase + "_passes"] = ""
            yield result


def rebuild(root=ROOT, out=ROOT):
    screens, pairs, supply = [], [], []
    cards = set()
    for gpu in (0, 1):
        pair = json.loads((root / f"pair{gpu}.json").read_bytes())
        cards.add(pair["uuid"])
        assert pair["reverse"] == bool(gpu) and set(pair["results"]) == {"1", "8"}
        screens.extend(screen_rows(root / f"screen{gpu}.json", pair, "xfirst", gpu))
        for n, group in pair["results"].items():
            assert set(group) == {"mx", "serial", "mx_control"}
            for k, r in group.items():
                assert r["replays_per_sample"] == 12
                row = {
                    "gpu": gpu,
                    "calls": int(n),
                    "comparison": k,
                    "base": "front" if k == "serial" else "mx",
                    "candidate": name(
                        pair["base"] if k == "mx_control" else pair["choice"][n]
                    ),
                }
                pairs.append(audit(row, r, bool(gpu)))
        for label in ("supply", "tuned"):
            data = json.loads((root / f"{label}{gpu}.json").read_bytes())
            assert data["device"] == pair["uuid"] and data["torch"] == pair["torch"]
            assert ("options" in data) == (label == "tuned")
            supply.extend(supply_rows(gpu, data))
    assert len(cards) == 2
    write(out / "screens.csv", screens)
    write(out / "paired.csv", pairs)
    write(out / "supply.csv", supply)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    root = parser.parse_args().root
    rebuild(root, root)
