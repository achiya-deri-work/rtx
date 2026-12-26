"""Recompute paired timing, routing drift and repair summaries for fixed pools."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from .compare_masked_updates import order, paired
from .report_e32_stack import distribution
from .report_e32_traces import write


def report(path):
    data = json.loads(path.read_bytes())
    e = data["e"]
    stable = data.get("stable", False)
    rows = data["rows"]
    keys = ["base", "1", "2", "4", "8", "16"]
    if e == 128:
        keys.append("32")
    recipes = data.get("recipes") or {}
    if recipes:
        keys = ["1", "4", *recipes]
    assert [(r["group"], r["key"]) for r in rows] == [
        (i, k) for i in range(4) for k in order(keys, i, data["reverse"])
    ]
    for k in keys:
        samples = data["stats"][k]
        assert len(samples) == (18 if e == 32 else 12)
        b = 4 if k in recipes else 1 if k == "base" else int(k)
        if stable and k not in recipes:
            assert (
                samples[0]["eager_id_differences"]
                == samples[-1]["eager_id_differences"]
                == 0
            )
            if b == 1:
                assert all(
                    s["eager_id_differences"] == s["vs_stable"] == 0 for s in samples
                )
        elif b == 1:
            assert all(s["changed"] == 0 for s in samples)
        pair = paired(rows, "1", k, "us")
        assert data["pairs"][k] == pair
        selected = [r for r in rows if r["key"] == k]

        def avg(name, items=samples):
            return mean(s[name] for s in items)

        yield {
            "source": path.name,
            "gpu": int(path.stem[-1]),
            "model": f"E{e}",
            "bounded": stable,
            "arm": k,
            "selector": "old" if k == "base" else "max",
            "pools": b,
            "samples_per_pool": e // (2 * b),
            "rows_per_expert": 1024 // b,
            "mean_rounds": avg("rounds"),
            "max_rounds": max(s["rounds"] for s in samples),
            "initial_surplus": avg("surplus") if stable else "",
            "changed_pct": avg("vs_stable" if stable else "changed") * 100,
            "selected_mass": avg("mass"),
            **distribution([r["us"] for r in selected], "us"),
            "init_us": median(r["init_us"] for r in selected) if stable else "",
            "vs_original": paired(rows, "base", k, "us")["speed"]
            if not recipes
            else "",
            "vs_fast": pair["speed"],
            "wins": sum(g > 1 for g in pair["groups"]),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    results = [r for path in sorted(folder.glob("p*.json")) for r in report(path)]
    write(folder / "summary.csv", results)
    trials = [
        r for path in sorted((folder / "tuning").glob("*.json")) for r in report(path)
    ]
    if trials:
        write(folder / "tuning" / "summary.csv", trials)
