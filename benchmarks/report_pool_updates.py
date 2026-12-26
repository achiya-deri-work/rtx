"""Validate complete training evidence for E128 balance policies."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .compare_masked_updates import order, paired
from .report_e32_stack import distribution
from .report_e32_traces import write
from .report_masked_e128 import ROOT


def results(folder):
    seen = {}
    for path in sorted(folder.glob("*.json")):
        d = json.loads(path.read_bytes())
        board = int(path.stem[-1])
        fmt = "nv" if "nv" in path.stem else "mx"
        keys = [fmt + "1", fmt + "4"]
        assert d["opt"] == ("adamw", "muon")[board] and d["seed"] == 741
        assert d["reverse"] == bool(board)
        prior = json.loads((ROOT / f"{d['opt']}741.json").read_bytes())
        assert all(d[k] == prior[k] for k in ("init", "validation", "torch", "device"))
        assert d["data"] == seen.setdefault("data", d["data"])
        assert set(d["history"]) == set(keys) and all(d["calls"][k] >= 4 for k in keys)
        assert [s["step"] for s in d["checks"]] == [12, 140, 268, 396, 524]
        assert [r["key"] for r in d["rows"]] == [
            k for g in range(4) for k in order(keys, g, bool(board))
        ]
        pair = paired(d["rows"], *keys)
        assert pair == d["pairs"]["_to_".join(keys)]
        for k in keys:
            h = d["history"][k]
            assert len(h) == 524 and all(isfinite(x) for item in h for x in item)
            if k == keys[0]:
                assert h == seen.setdefault((board, k), h)
            rows = [s for s in d["rows"] if s["key"] == k]
            assert [r["step"] for r in rows] == list(range(44, 525, 32))
            scores = [r["scores"][k] for r in d["checks"]]
            assert all(
                0 < loss < float("inf") and 0 <= acc <= 1 for loss, acc in scores
            )
            if k == keys[0]:
                assert scores == seen.setdefault((board, k, "validation"), scores)
            wall = [r["wall_ms"] for r in rows]
            times = [median(r["phase_ms"][i] for r in rows) for i in range(3)]
            yield {
                "source": path.name,
                "optimizer": d["opt"],
                "format": fmt,
                "pools": int(k[-1]),
                "recipe": d.get("variant") or "plain" if k == keys[1] else "global",
                **distribution(wall, "ms"),
                "tokens_s": 32768000 / median(wall),
                "fwd_ms": times[0],
                "bwd_ms": times[1],
                "opt_ms": times[2],
                "peak_mib": d["setup"][k]["peak"] / 2**20,
                "speed": pair["speed"] if k == keys[1] else 1,
                "wins": sum(v > 1 for v in pair["groups"]) if k == keys[1] else "",
                "min_group": min(pair["groups"]) if k == keys[1] else "",
                "loss": scores[-1][0],
                "accuracy": scores[-1][1],
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    write(folder / "updates.csv", list(results(folder)))
