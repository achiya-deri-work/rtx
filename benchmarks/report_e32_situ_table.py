"""Recheck E32 derivative comparisons and summarize the four interleaved groups."""

import argparse
import json
from pathlib import Path
from statistics import median

from .compare_masked_updates import order, paired
from .report_e32_residual import check
from .report_e32_stack import distribution
from .report_e32_traces import write

MX = "mx_side_v4_count"
NV = "nv_side_rotary_count"


def screen(folder):
    for name in ("lut0", "lut1", "vlut0", "vlut1", "mlut0", "mlut1"):
        file = folder / f"{name}.json"
        d = json.loads(file.read_bytes())
        board = int(file.stem[-1])
        assert d["reverse"] == bool(board)
        assert d.get("matched", False) == file.name.startswith("mlut")
        assert set(d["data"]) == {"True", "False"}
        for routed, trial in d["data"].items():
            assert not trial["invalid"]
            keys = list(trial["pairs"])
            assert keys[0] == "base" and set(keys) == set(trial["times"])
            rows = trial["rows"]
            assert [(r["key"], r["group"]) for r in rows] == [
                (k, g) for g in range(4) for k in order(keys, g, d["reverse"])
            ]
            for k in keys:
                p = paired(rows, "base", k, "us")
                assert p == trial["pairs"][k]
                yield dict(
                    file=file.name,
                    board=board,
                    expert="routed" if routed == "True" else "shared",
                    corrected=routed == "True" or d.get("matched", False),
                    key=k,
                    **distribution([r["us"] for r in rows if r["key"] == k], "us"),
                    speed=p["speed"],
                    wins=sum(x > 1 for x in p["groups"]),
                    setup_s=trial["times"][k],
                )


def updates(folder):
    for i in (0, 1):
        path = folder / f"etbl{i}.json"
        d = json.loads(path.read_bytes())
        check(path, i, d)
        for k in d["variants"]:
            if "+split" in k:
                calls = d["projection_counts"][k]
                assert (
                    min(calls["shared"], calls["routed"]) >= 6 and calls["rotary"] == 6
                )
                assert calls["evict_shared"] == calls["evict_routed"] == 1
            rows = [r for r in d["rows"] if r["key"] == k]
            p = paired(d["rows"], NV, k)
            yield dict(
                board=i,
                optimizer=d["meta"]["opt"],
                key=k,
                **distribution([r["wall_ms"] for r in rows], "ms"),
                **{
                    name: median(r["phase_ms"][j] for r in rows)
                    for j, name in enumerate(("fwd_ms", "bwd_ms", "opt_ms"))
                },
                vs_mx=paired(d["rows"], MX, k)["speed"],
                vs_nv=p["speed"],
                wins=sum(x > 1 for x in p["groups"]),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    kernels = list(screen(folder))
    steps = list(updates(folder))
    write(folder / "screen.csv", kernels)
    write(folder / "updates.csv", steps)
