"""Recheck E32 overlap against matching per-sample routing and gradient history."""

import argparse
import json
from pathlib import Path
from statistics import median

from .report_bidi_targets import TARGET
from .report_e32_bins import timings
from .report_e32_stack import write
from .transfer_situ_products import SCHEDULES


def summary(folder, confirm=False):
    schedules = {"half": SCHEDULES["half"]} if confirm else SCHEDULES
    stem = "econfirm" if confirm else "eproducts"
    for i, opt in enumerate(("adamw", "muon")):
        path = folder / f"{stem}{i}.json"
        run = json.loads(path.read_bytes())
        archive = json.loads((folder.parent / "bins" / f"ebins{i}.json").read_bytes())
        assert run["archive"] == archive["archive"] and run["meta"] == archive["meta"]
        assert run["reverse"] == (bool(i) ^ confirm)
        assert run["history"]["mx"] == archive["history"]["mx_bins"]
        assert run["history"]["nv"] == archive["history"]["guard"]
        assert run["variants"]["mx"] == archive["variants"]["mx_bins"]
        assert run["variants"]["nv"] == archive["variants"]["guard"]
        assert set(run["variants"]) == {"mx", "nv", *schedules}
        for key, changes in schedules.items():
            assert run["plans"][key]["shared"] == {
                **run["plans"]["nv"]["shared"],
                **changes,
            }
            assert run["variants"][key] == run["variants"]["nv"]
        for a, b in zip(run["checks"], archive["checks"], strict=True):
            assert a["scores"]["nv"] == b["scores"]["guard"]
            assert a["scores"]["mx"] == b["scores"]["mx_bins"]

        ref = median(row["wall_ms"] for row in run["rows"] if row["key"] == "mx")
        for row in timings(path, opt):
            row["gap_ms"] = (
                max(0, row["ms_p50"] - ref / TARGET) if row["key"] != "mx" else ""
            )
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    write(folder / "updates.csv", [*summary(folder), *summary(folder, True)])
