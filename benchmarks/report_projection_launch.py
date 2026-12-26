"""Audit CUDA graph nodes and isolate launch settings in D512 O timing."""

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import median

from .report_projection_turns import ROOT as TURNS
from .report_projection_turns import name, paired_rows, screen_rows, write

ROOT = TURNS.parent / "launch"


def check_nodes(doc, pair):
    assert doc["device"] == pair["uuid"]
    assert doc["source"] and all(
        pair["source"][k] == v for k, v in doc["source"].items()
    )
    assert len(doc["rows"]) == 36
    for spec in product((1, 0), (1, 0, 2), (-1, 0, 100), (-1, 100)):
        cluster, signal, producer, consumer = spec
        r = doc["rows"][name(spec)]
        a, b = r["pack"], r["gemm"]
        assert a["cluster"] == a["required"] == b["required"] == [0, 0, 0]
        assert b["cluster"] == [cluster] * 3
        assert (a["grid"], a["block"], a["smem"]) == (1792, 128, 0)
        assert (b["grid"], b["block"], b["smem"]) == (128, 320, 70672)
        assert (a["carveout"], b["carveout"]) == (producer, consumer)
        assert r["edge"] == ([1, 1, 0] if signal else [0, 0, 0])


def changes(rows):
    for gpu in (0, 1):
        for n in (1, 8):
            us = {
                tuple(map(int, r["config"].split("_"))): r["fwd_us"]
                for r in rows
                if r["gpu"] == gpu and r["calls"] == n and r["train"]
            }
            assert len(us) == 36
            for axis, idx, old, new in (
                ("no_cluster", 0, 1, 0),
                ("early_vs_serial", 1, 0, 1),
                ("early_vs_late", 1, 2, 1),
                ("pack_l1", 2, -1, 0),
                ("pack_smem", 2, -1, 100),
                ("gemm_smem", 3, -1, 100),
            ):
                speeds = [
                    v / us[(*key[:idx], new, *key[idx + 1 :])]
                    for key, v in us.items()
                    if key[idx] == old
                ]
                yield {
                    "gpu": gpu,
                    "calls": n,
                    "axis": axis,
                    "pairs": len(speeds),
                    "wins": sum(v > 1 for v in speeds),
                    "median": median(speeds),
                }


def rebuild(root=ROOT, out=ROOT):
    screens, pairs = [], []
    devices = set()
    for gpu in (0, 1):
        path = root / f"screen{gpu}.json"
        pair = json.loads((root / f"pair{gpu}.json").read_bytes())
        assert pair["reverse"] == bool(gpu) and set(pair["results"]) == {"1", "8"}
        devices.add(pair["uuid"])
        check_nodes(json.loads((root / f"attrs{gpu}.json").read_bytes()), pair)
        screens.extend(screen_rows(path, pair, "launch", gpu))
        pairs.extend(paired_rows(root, gpu, pair, [0, 1, -1, -1]))
    assert len(devices) == 2
    write(out / "ablation.csv", list(changes(screens)))
    write(out / "screens.csv", screens)
    write(out / "paired.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    a = p.parse_args()
    rebuild(a.root, a.root)
