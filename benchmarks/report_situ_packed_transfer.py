"""Check paired schedules and report all measured H128 writeback phases."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import compare_situ_packed_transfer as task
from .report_nvfp4_tail import write
from .report_situ_adam_pack import pair_rows


def observations(doc, reverse):
    pairs = {"mx": [], "dynamic": []}
    records = doc["groups"]
    assert len(records) == 4
    for i, g in enumerate(records):
        order = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")[i]
        if reverse:
            order = order.translate(str.maketrans("AB", "BA"))
        assert len(g) == 12
        for k, v in pairs.items():
            kept = [t for t in g if t["key"] in (k, "staged")]
            assert "".join("A" if t["key"] == k else "B" for t in kept) == order
            v.append(
                {a: [t["ms"] for t in kept if t["key"] == a] for a in (k, "staged")}
            )
    return pairs


def audit(d, idx, device):
    s = task.CASES[idx]
    assert d["case"] == idx and d["shape"] == list(s)
    assert d["reverse"] == bool(device) and d["sweep_mib"] == 256 and d["updates"] == 6
    assert d["sources"] == task.hashes(idx)
    p = task.plans(idx)
    assert d["nv"] == json.loads(json.dumps(asdict(p["nv"])))
    assert d["mx"] == json.loads(json.dumps(p["mx"].to_dict()))
    for key in ("separate", "mx", "dynamic", "staged"):
        assert (
            d["counts"][key].get("routed", 0)
            == d["counts"][key].get("input_first", 0)
            == int(key != "mx")
        )
        assert len(d["checks"][key]) == 5
        assert all(0.85 < c <= 1.0001 and 0 <= e < 0.6 for c, e in d["checks"][key])
    rows = []
    for name, groups in observations(d, device).items():
        for r in pair_rows(device, name, "staged", groups):
            rows.append(
                {
                    "experts": s[0],
                    "tokens": s[0] * s[1] // s[2],
                    **r,
                    "pooled": r["base_p50_us"] / r["writer_p50_us"],
                    "minimum": min(r[f"group{i}"] for i in range(1, 5)),
                }
            )
    return rows


def report(folder, partial=False):
    rows = []
    for i in task.CASES:
        pair = []
        for device in range(2):
            f = folder / f"case{i}gpu{device}.json"
            if partial and not f.exists():
                continue
            d = json.loads(f.read_text())
            pair.append(d)
            metrics = audit(d, i, device)
            rows.extend(metrics)
            print(
                i,
                device,
                [
                    (r["control"], r["phase"], round(r["paired"], 4), r["passing"])
                    for r in metrics
                    if r["phase"] in ("forward", "backward", "total")
                ],
            )
        if len(pair) == 2:
            a, b = pair
            assert a["device"] != b["device"] and a["torch"] == b["torch"]
    if rows:
        write(folder / "timing.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=task.ROOT)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    report(a.folder, a.partial)
