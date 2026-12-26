"""Compare E32 router schedules while checking each archived precision trajectory."""

import argparse
import json
from pathlib import Path

from .report_e32_stack import updates
from .report_e32_traces import write


def compare(root, opt, board):
    stem = f"stackmx{opt}"
    raw = (root.parent / f"stack{board}.json").read_bytes()
    old = json.loads((root.parent / f"{stem}{board}.json").read_text())
    new = json.loads((root / f"{stem}cached{board}.json").read_text())
    assert "router" not in old and new["router"] == {
        "flat_row_backend": "warp_cached",
        "qb_backend": "native_warp_fused",
    }
    assert new["opt"] == opt and new["control"] == "mx"
    assert new["tokens"] == 4096 * (board + 1)
    for field in (
        "seed",
        "init",
        "data",
        "validation",
        "history",
        "checks",
        "orders",
        "opt",
        "control",
        "plans",
        "preparation",
        "inline_phases",
        "counts",
    ):
        assert old[field] == new[field], (opt, board, field)
    baseline = updates(old, raw)
    current = updates(new, raw)
    return {
        **current,
        "original_paired": baseline["paired"],
        "mx_router_speedup": baseline["ref_ms_p50"] / current["ref_ms_p50"],
        "nv_router_speedup": baseline["nv_ms_p50"] / current["nv_ms_p50"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    rows = [compare(root, opt, i) for opt in ("adamw", "muon") for i in (0, 1)]
    write(root / "updates.csv", rows)
