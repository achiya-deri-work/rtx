"""Rebuild timing and qualification tables for the E32 directed multiply."""

import argparse
import math
from pathlib import Path
from statistics import median

from benchmarks.archive_sources import same_sources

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
        assert same_sources(
            d["sources"],
            driver.sources(idx),
            "0219a302a940c9c1e9657fa93211b2554f7c9770975538daf067167395b63db2",
            "661652160bd285ee2027fdd58e2030f4ee31ea8cb07bf16383668b8a76c3e01c",
            "a7c65ff0a5a55968a79036e3723e75fba017165f22c3a5cbc2df50c634673f9c",
            "ebaf8dd80327023373fd92e71b263c563a7e7bfd73a61683225000c7f8f742cf",
        )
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
                assert same_sources(
                    d["rz_sources"],
                    trial.sources(idx),
                    "9f7d8bdebfdd5db56d3202fc3bb0d7d80d0c5098d8c24436180fa2f80e70f5a0",
                    "a2848b820bca5651e1e6c7bcf72da141e2ff05fcb96bd699e2aa35544f951209",
                )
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
