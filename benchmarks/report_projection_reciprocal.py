"""Audit D512 scale checks, paired training replays and single-axis effects."""

import argparse
import json
import struct
from pathlib import Path
from statistics import median

from .report_projection_turns import ROOT as TURNS
from .report_projection_turns import paired_rows, screen_rows, write

ROOT = TURNS.parent / "reciprocal"


def inverse_bits():
    for outer in (1 / 1024, 1 / 128):
        for code in range(8, 127):
            scale = (1 + (code % 8) / 8) * 2 ** (code // 8 - 7)
            yield struct.unpack("<I", struct.pack("<f", 1 / (outer * scale)))[0]


def changes(rows):
    for gpu in (0, 1):
        for n in (1, 8):
            us = {
                tuple(map(int, r["config"].split("_"))): r["fwd_us"]
                for r in rows
                if r["gpu"] == gpu and r["calls"] == n and r["train"]
            }
            assert len(us) == 36
            for bit, axis in [(1, "short_rcp"), (2, "permute")]:
                # Exclude the registered control. Only the prototypes reuse the BF16 words.
                speeds = [
                    t / us[(w, j, p, m | bit)]
                    for (w, j, p, m), t in us.items()
                    if m & bit == 0 and (w, j, p, m) != (4, 7168, 16, 0)
                ]
                assert len(speeds) == 17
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
        assert (
            pair["inverse_bits"]
            == json.loads(path.read_bytes())["inverse_bits"]
            == list(inverse_bits())
        )
        assert pair["reverse"] == bool(gpu) and set(pair["results"]) == {"1", "8"}
        devices.add(pair["uuid"])
        screens.extend(screen_rows(path, pair, "reciprocal", gpu))
        fixed = json.loads((root / f"fixed{gpu}.json").read_bytes())
        assert fixed["inverse_bits"] == pair["inverse_bits"]
        pairs.extend(paired_rows(root, gpu, pair, [4, 7168, 4, 3]))
    assert len(devices) == 2
    write(out / "ablation.csv", list(changes(screens)))
    write(out / "screens.csv", screens)
    write(out / "paired.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    a = p.parse_args()
    rebuild(a.root, a.root)
