"""Rebuild one-grid SiTU timings, checking every archived training reading."""

import argparse
import json
from itertools import combinations
from statistics import median

from . import confirm_dense_pack as holdout
from .compare_masked_updates import order, paired
from .report_dense_rounding import DEST as CONTROL
from .report_e32_stack import distribution
from .report_e32_traces import write
from .report_masked_e128 import verify_pair

ROOT = CONTROL.parent / "pack_grid"
CASES = (
    "packrun0",
    "packrun1",
    "packrepeat0",
    "packwide1",
    "adamw741",
    "adamw742",
    "adamw743",
)


def checked(folder, name):
    doc = json.loads((folder / f"{name}.json").read_bytes())
    if name.startswith("adamw"):
        seed = int(name[-3:])
        verify_pair(doc, "adamw", seed, 8192)
        holdout.verify(doc, seed)
        assert (folder / "plans.json").read_bytes() == holdout.plan_bytes()
        rows = [dict(r, key={"A": "mx", "B": "x4"}[r["arm"]]) for r in doc["rows"]]
        assert set(doc["ratios"]) == {"gpu_ms", "wall_ms"}
        for field, values in doc["ratios"].items():
            assert values == paired(rows, "mx", "x4", field)["groups"]
        return doc, rows, ("mx", "x4")
    board = int(name[-1])
    width = 1024 if name == "packwide1" else 512
    ref = CONTROL / ("rnd1024_1.json" if width == 1024 else f"cfrnd512_{board}.json")
    old = json.loads(ref.read_bytes())
    assert doc["width"] == width
    for field in (
        "opt",
        "init",
        "task",
        "training",
        "validation",
        "screen",
        "device",
        "torch",
    ):
        assert doc[field] == old[field]
    assert doc["packs"] == (["x4", "w4"] if name.startswith("packrun") else ["x4"])
    keys = ("mx", "both", *doc["packs"])
    reverse = bool(board) or name == "packrepeat0"
    assert doc["reverse"] == reverse
    rows = doc["rows"]
    assert [r["key"] for r in rows] == [
        k for i in range(4) for k in order(keys, i, reverse)
    ]
    for a, b in combinations(keys, 2):
        assert doc["pairs"][f"{a}_to_{b}"] == paired(rows, a, b)
    for k in keys:
        ref_key = "mx" if k == "mx" else "both"
        assert doc["counts"][k] == ({} if k == "mx" else old["counts"]["both"])
        assert (
            len(doc["history"][k]) == 524
            and doc["history"][k] == old["history"][ref_key]
        )
        assert [(r["step"], r["group"]) for r in rows if r["key"] == k] == [
            (44 + 32 * i, i // 4) for i in range(16)
        ]
        for c, d in zip(doc["checks"], old["checks"], strict=True):
            assert c["step"] == d["step"] and c["scores"][k] == d["scores"][ref_key]
    return doc, rows, keys


def summary(folder, name):
    doc, rows, keys = checked(folder, name)
    for k in keys:
        seq = [r for r in rows if r["key"] == k]
        data = {
            "run": name,
            "opt": doc["opt"],
            "width": doc.get("width", 512),
            "seed": doc.get("seed", 741),
            "arm": k,
        }
        for field in ("wall_ms", "gpu_ms"):
            data.update(distribution([r[field] for r in seq], field))
        for j, field in enumerate(("forward_ms", "backward_ms", "optimizer_ms")):
            data.update(distribution([r["phase_ms"][j] for r in seq], field))
        setup = doc["setup"][k if "both" in keys else ("A" if k == "mx" else "B")]
        data["resident_mib"] = setup["resident"] / 2**20
        data["setup_peak_mib"] = setup.get("peak", setup.get("peak_extra")) / 2**20
        mx = paired(rows, "mx", k)
        data["vs_mx"] = mx["speed"]
        data["pooled"] = (
            median([r["wall_ms"] for r in rows if r["key"] == "mx"])
            / data["wall_ms_p50"]
        )
        data["passed"] = sum(x >= 1.30 for x in mx["groups"])
        data.update({f"group{i}": x for i, x in enumerate(mx["groups"])})
        nv = paired(rows, "both", k) if "both" in keys and k != "mx" else None
        data["vs_nv"] = nv["speed"] if nv else None
        data["won"] = sum(x > 1 for x in nv["groups"]) if nv else None
        yield data


def screen(folder, i):
    doc = json.loads((folder / f"tripack{i}.json").read_bytes())
    ref = json.loads((folder / f"packrun{i}.json").read_bytes())
    assert doc["device"] == ref["device"] and doc["torch"] == ref["torch"]
    for sample in doc["rows"]:
        m, k, h = sample["shape"]
        us = sample["us"]
        assert set(us) == {"base"} | {f"{w}_{x}" for w in (2, 4, 8, 16) for x in (0, 1)}
        for tag, t in us.items():
            assert len(t) == 24 and min(t) > 0
            label = (
                tag
                if tag == "base"
                else ("x" if tag.endswith("_0") else "w") + tag.split("_")[0]
            )
            yield {
                "board": i,
                "tokens": m,
                "width": k,
                "hidden": h,
                "grid": label,
                "setup_s": sample["setup"][tag],
                "median_us": median(t),
                "vs_base": median(us["base"]) / median(t),
            }


def report(folder, out):
    records = [row for case in CASES for row in summary(folder, case)]
    screen_rows = [row for i in (0, 1) for row in screen(folder, i)]
    assert len(screen_rows) == 90
    out.mkdir(exist_ok=True, parents=True)
    write(out / "updates.csv", records)
    write(out / "packs.csv", screen_rows)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--out", type=Path, default=ROOT)
    a = p.parse_args()
    report(a.folder, a.out)
