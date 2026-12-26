"""Audit held-out D512 forward store choices and paired scale-order screens."""

import argparse
import json
from pathlib import Path
from statistics import median

from .report_projection_turns import ROOT as TURNS
from .report_projection_turns import audit, name, screen_rows, write

ROOT = TURNS.parent / "burst"


def scale_order(rows):
    for gpu in (0, 1):
        for depth in (1, 8):
            times = {
                r["config"]: r["fwd_us"]
                for r in rows
                if r["gpu"] == gpu and r["calls"] == depth and r["train"]
            }
            ratios = [
                t / times["1" + k[1:]] for k, t in times.items() if k.startswith("0_")
            ]
            assert len(ratios) == 16
            yield {
                "gpu": gpu,
                "calls": depth,
                "post_wins": sum(x > 1 for x in ratios),
                "post_speed": median(ratios),
            }


def rebuild(root=ROOT, out=ROOT):
    devices = set()
    screens, pairs = [], []
    for gpu in (0, 1):
        pair = json.loads((root / f"pair{gpu}.json").read_bytes())
        devices.add(pair["uuid"])
        assert pair["reverse"] == bool(gpu)
        assert set(pair["results"]) == {"1", "8"}
        screens.extend(screen_rows(root / f"screen{gpu}.json", pair, "burst", gpu))
        confirmed = json.loads((root / f"confirm{gpu}.json").read_bytes())
        for key in ("base", "screen", "uuid", "reverse", "torch"):
            assert confirmed[key] == pair[key]
        assert set(confirmed["results"]) == {"1", "8"}
        assert confirmed["grad"] == {
            "dx": "coop_3",
            "dw": "64x64",
            "prepack": False,
            "parallel": "dw_first",
        }
        times = {
            (r["calls"], r["config"]): r["fwd_us"]
            for r in screens
            if r["gpu"] == gpu and r["train"]
        }
        base = name(pair["base"])
        eligible = [
            k for (depth, k), v in times.items() if depth == 8 and v <= times[8, base]
        ]
        assert name(confirmed["choice"]) == min(
            eligible, key=lambda k: (times[1, k], k != base)
        )
        for mode, doc in (("independent", pair), ("joint_choice", confirmed)):
            for n, data in doc["results"].items():
                assert set(data) == (
                    {"mx", "serial", "mx_control"}
                    if mode == "independent"
                    else {"mx", "serial"}
                )
                for k, r in data.items():
                    assert r["replays_per_sample"] == 12
                    winner = (
                        doc["choice"] if mode == "joint_choice" else doc["choice"][n]
                    )
                    row = {
                        "gpu": gpu,
                        "calls": int(n),
                        "policy": mode,
                        "comparison": k,
                        "base": "front" if k == "serial" else "mx",
                        "candidate": base if k == "mx_control" else name(winner),
                    }
                    pairs.append(audit(row, r, bool(gpu)))
    assert len(devices) == 2
    write(out / "scale.csv", list(scale_order(screens)))
    write(out / "screens.csv", screens)
    write(out / "paired.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    a = p.parse_args()
    rebuild(a.root, a.root)
