"""Summarize paired full-step cost separately from instrumented Muon costs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles

from . import profile_tail_head_hybrid as p
from .compare_situ_backward import ORDERS
from .report_nvfp4_tail import write


def summarize(root, seed, mode):
    r = json.loads((root / p.b.DEST / f"timing-{mode}-{seed}.json").read_text())
    meta = r["metadata"]
    groups = r["groups"]
    labels = {meta[k]: k for k in ("A", "B")}
    source = sha256(
        Path(p.__file__).read_bytes()
        + p.bench.fingerprint().encode()
        + p.b.source().encode()
    ).hexdigest()
    if (
        meta["source"] != source
        or meta["seed"] != seed
        or set(labels) != {mode, "five"}
        or r["gap_s"] != 4
        or r["clock"] != "cuda"
        or r["repeats"] != 6
        or [g["order"] for g in groups] != list(ORDERS)
    ):
        raise ValueError("Unmatched measurement")
    if (
        sha256(p.b.h.path(root, "pre", seed).read_bytes()).hexdigest() != meta["ref"]
        or meta["board"] != p.b.control(root, "pre", seed)["board"]
    ):
        raise ValueError("Reference has changed")
    a, b = labels["five"], labels[mode]
    ratios = [median(g[b]) / median(g[a]) for g in groups]
    row = {
        "seed": seed,
        "mode": mode,
        "change_pct": 100 * (median(ratios) - 1),
        "slower_groups": sum(z > 1 for z in ratios),
        "range_pct": 100 * (max(ratios) - min(ratios)),
    }
    for key, label in (("five", a), ("candidate", b)):
        x = [v for g in groups for v in g[label]]
        phases = r["phases"][meta[label]]
        if len(x) != 16 or len(phases["samples"]) != 16 or not phases["state418"]:
            raise ValueError("Missing samples")
        q = quantiles(x, n=100, method="inclusive")
        row.update(
            {
                key + "_p50": median(x),
                key + "_p95": q[94],
                key + "_p99": q[98],
                key + "_muon": phases["median"]["muon"],
            }
        )
    row["pooled_change_pct"] = 100 * (row["candidate_p50"] / row["five_p50"] - 1)
    row["muon_change_pct"] = 100 * (row["candidate_muon"] / row["five_muon"] - 1)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=p.study.ROOT)
    root = ap.parse_args().root
    write(
        root / p.b.DEST / "timings.csv",
        [summarize(root, s, m) for s in (713, 714) for m in ("raw", "matched", "all")],
    )
