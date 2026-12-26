"""Check the 3K paired runs against the earlier screens and summarize error."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .compare_masked_updates import order, paired
from .pool_curves import write_view
from .report_e32_traces import write


def read(f):
    return json.loads(f.read_bytes())


def keys(e, fmt):
    if e == 32:
        return [fmt + "_side_count", fmt + "_pools_side_count"]
    return [fmt + "1", fmt + "4"]


def screen(folder, e, fmt, i):
    if e == 32:
        return read(folder / "small" / f"sp32{fmt}{i}.json")
    return read(folder / "training" / f"speed{fmt}{i}.json")


def summary(d, e, fmt, i):
    a, b = keys(e, fmt)
    base = {"experts": e, "format": fmt, "optimizer": ("adamw", "muon")[i]}
    assert d["reverse"] == bool(i)
    assert set(d["history"]) == {a, b}
    if e == 32:
        assert d["calls"]["setup"] >= 6 and d["calls"]["validation"] >= 480

    def record(step, window, scores, rows, speed):
        left, right = scores[a], scores[b]
        assert all(0 < x[0] < float("inf") and 0 <= x[1] <= 1 for x in (left, right))
        return {
            **base,
            "step": step,
            "window": window,
            "targets": window * 77 * (e // 2),
            "loss_global": left[0],
            "loss_pools": right[0],
            "delta_loss": right[0] - left[0],
            "error_global_pct": 100 * (1 - left[1]),
            "error_pools_pct": 100 * (1 - right[1]),
            "delta_error_pp": 100 * (left[1] - right[1]),
            "global_ms": median(x["wall_ms"] for x in rows if x["key"] == a)
            if rows
            else "",
            "pools_ms": median(x["wall_ms"] for x in rows if x["key"] == b)
            if rows
            else "",
            "speed": speed.get("speed", ""),
            "wins": sum(x > 1 for x in speed["groups"]) if speed else "",
        }

    for step in d["checks"]:
        rows = []
        speed = {}
        if step["step"] == 524:
            rows = d["rows"]
            speed = paired(rows, a, b)
            assert d["pairs"][a + "_to_" + b] == speed
        yield record(step["step"], 16, step["scores"], rows, speed)
    if "wide" in d:
        rows = [row for row in d["late_rows"] if row["group"] >= 0]
        assert [(r["group"], r["key"]) for r in rows] == [
            (g, k) for g in range(4) for k in order([a, b], g, bool(i))
        ]
        assert all(r["count"] == 125 for r in rows)
        for k in [a, b]:
            assert [r["step"] for r in rows if r["key"] == k] == list(
                range(1125, 3001, 125)
            )
        speed = paired(rows, a, b)
        assert d["late_speed"] == speed
        yield record(3000, 128, d["wide"], rows, speed)


def report(folder):
    histories = []
    small = []
    paired_data = {}
    initial = {}
    for e in [128, 32]:
        for fmt in ["nv", "mx"]:
            for i in [0, 1]:
                original = screen(folder, e, fmt, i)
                small.append(list(summary(original, e, fmt, i))[-1])
                f = folder / "learning" / f"learn{e}{fmt}{i}.json"
                if not f.exists():
                    continue
                d = read(f)
                assert d["steps"] == 3000 and d["seed"] == 741
                assert d["checks"][:5] == original["checks"]
                assert (
                    d["device"] == original["device"]
                    and d["torch"] == original["torch"]
                )
                assert d["init"] == (original["meta"] if e == 32 else original)["init"]
                assert d["init"] == initial.setdefault(e, d["init"])
                assert d["task"]["targets_per_step"] == 77 * e // 2
                assert d["task"]["validation_targets"] == 16 * 77 * e // 2
                assert (
                    d["task"]["mask_seed"],
                    d["task"]["validation_seed"],
                    d["extra"]["seed"],
                ) == (8741, 19873, 19874)
                if e == 32:
                    assert d["calls"]["validation"] >= 6 * (11 * 16 + 128)
                else:
                    assert (
                        d["recipe"]
                        == original["recipe"]
                        == {"steps": 3, "jitter": 0.05, "bins": 2048}
                    )
                for k, h in d["history"].items():
                    assert h[:524] == original["history"][k]
                    assert len(h) == 3000 and all(isfinite(v) for r in h for v in r)
                assert [v["step"] for v in d["checks"]] == [
                    12,
                    140,
                    268,
                    396,
                    524,
                    1000,
                    1500,
                    2000,
                    2500,
                    3000,
                ]
                assert (d["task"], d["extra"]) == paired_data.setdefault(
                    e, (d["task"], d["extra"])
                )
                assert d["extra"]["targets"] == 128 * 77 * e // 2
                assert d["extra"]["start"] >= 3000 * 512 * e // 2
                histories.extend(summary(d, e, fmt, i))
    write(folder / "screens.csv", small)
    if histories:
        write_view(folder / "learning" / "index.html", histories)
        write(folder / "learning" / "history.csv", histories)
        write(
            folder / "learning" / "final.csv",
            [r for r in histories if r["window"] == 128],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
