"""Rebuild timing and qualification tables for the E32 directed multiply."""

import argparse
import math
from pathlib import Path
from statistics import median

from . import compare_situ_scale_rz as trial
from . import report_situ_floor as prior
from .report_nvfp4_tail import write
from .report_situ_e32 import CASES, load


def screens(root, card, device):
    idx = 0 if card else 5
    for stem, driver in (("split", trial.screen.previous), ("mul", trial.screen)):
        d = load(root, f"{stem}{card}")
        assert d["uuid"] == device and d["reverse"] == bool(card)
        assert d["torch"] == "2.15.0+cu132"
        assert d["case"] == idx and d["shape"] == list(CASES[idx])
        assert d["sources"] == driver.sources(idx)
        expected = (
            {s + "_" + f for s in ("tail", "early", "side") for f in ("tile", "row")}
            if stem == "split"
            else {"r", "t", "d", "rt", "rd", "td", "rtd"}
        )
        assert d["ms"].keys() == expected | {"current"}
        for k, rows in d["ms"].items():
            assert len(rows) == 12 and d["setup"][k] > 0
            assert len(d["checks"][k]) == 5 and all(
                0.85 < c <= 1.0001 and 0 <= err < 0.6 for c, err in d["checks"][k]
            )
            assert all(len(r) == 4 and all(0 < v < math.inf for v in r) for r in rows)
            yield {
                "screen": stem,
                "device": card,
                "tokens": CASES[idx][1] * 8,
                "schedule": k,
                **{
                    phase + "_us": median(r[i] for r in rows) * 1000
                    for i, phase in enumerate(("forward", "backward", "adamw", "total"))
                },
            }


def report(root):
    devices = set()
    rows, studies = [], []
    for card in (0, 1):
        audit = load(root, f"exact{card}")
        assert audit["checked"] == 0x7F800001 and audit["mismatches"] == 0
        device = audit["uuid"]
        devices.add(device)
        studies.extend(screens(root, card, device))
        for idx in (5, 0):
            for mirror in (False, True):
                d = load(root, f"pair_{idx}_{int(mirror)}_{card}")
                assert d["device"] == device and d["torch"] == audit["torch"]
                assert d["rz_sources"] == trial.sources(idx)
                assert d["rz_plan"] == trial.PLAN and d["incumbent"] == "cta_low"
                rows.extend(prior.timing(d, idx, card, mirror))
    assert len(devices) == 2
    balanced = list(prior.balanced(rows))
    write(root / "timing.csv", rows)
    write(root / "balanced.csv", balanced)
    write(root / "screens.csv", studies)
    return balanced


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=trial.ROOT)
    for row in report(p.parse_args().root):
        if row["phase"] in ("backward", "total"):
            print(
                row["device"],
                row["tokens"],
                row["control"],
                row["phase"],
                round(row["speedup"], 4),
                row["passing"],
            )
