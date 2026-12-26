"""Verify single-body packing results and regenerate D512 timing tables."""

import argparse
import json
from pathlib import Path

from .report_projection_turns import ROOT as TURNS
from .report_projection_turns import audit, screen_rows, write

ROOT = TURNS.parent / "fold"


def rebuild(root=ROOT, out=ROOT):
    devices = set()
    screens, pairs = [], []
    for gpu in (0, 1):
        device = None
        for study in ("fold", "preset"):
            pair = json.loads((root / f"{study}pair{gpu}.json").read_bytes())
            if device is None:
                device = pair["uuid"]
                devices.add(device)
            assert device == pair["uuid"]
            assert pair["reverse"] == bool(gpu)
            assert set(pair["results"]) == {"1", "8"}
            screens.extend(screen_rows(root / f"{study}{gpu}.json", pair, study, gpu))
            for n, data in pair["results"].items():
                assert set(data) == {"mx", "serial", "mx_control"}
                for k, r in data.items():
                    assert r["replays_per_sample"] == 12
                    row = {
                        "gpu": gpu,
                        "study": study,
                        "calls": int(n),
                        "comparison": k,
                        "base": "front" if k == "serial" else "mx",
                        "candidate": "front"
                        if k == "mx_control" or pair["choice"][n] == pair["base"]
                        else "selected",
                    }
                    pairs.append(audit(row, r, bool(gpu)))
    assert len(devices) == 2
    write(out / "screens.csv", screens)
    write(out / "paired.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    a = p.parse_args()
    rebuild(a.root, a.root)
