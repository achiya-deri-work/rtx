"""Verify and compare matched E32 router schedules and zero-safe shared SiTU."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from .compare_masked_updates import order, paired
from .report_e32_stack import distribution
from .report_e32_traces import clean, graphs, write
from .report_masked_profile import interval


def timings(path, opt):
    data = json.loads(path.read_bytes())
    assert data["meta"]["opt"] == opt and data["meta"]["seed"] == 741
    assert [v["step"] for v in data["checks"]] == [12, 140, 268, 396, 524]
    labels = list(data["variants"])
    assert list(data["history"]) == labels or list(data["history"]) == labels[::-1]
    entries = data["rows"]
    assert [r["key"] for r in entries] == [
        key for group in range(4) for key in order(labels, group, data["reverse"])
    ]
    for key, (mode, stride, corrected) in data["variants"].items():
        base = "mx" if mode == "mx" else "nv"
        assert len(data["history"][key]) == 524
        assert data["history"][key] == data["history"][base]
        assert all(r["scores"][key] == r["scores"][base] for r in data["checks"])
        if base == "nv":
            assert data["plans"][key]["shared"]["adjoint_path"] == (
                "paired_corrected" if corrected else "paired_evict"
            )
        if key.startswith("tile"):
            assert data["plans"][key]["rewrites"]["rotary"] == 6
        rows = [r for r in entries if r["key"] == key]
        assert [r["step"] for r in rows] == [12 + 32 * i for i in range(1, 17)]
        rel = paired(entries, base, key)
        mx = next(
            (
                k
                for k, (m, s, _) in data["variants"].items()
                if m == "mx" and s == stride
            ),
            None,
        )
        ratios = paired(entries, mx, key) if mx else None
        if mx and base == "nv":
            assert ratios == data["pairs"][f"{mx}_to_{key}"]
        vs_guard = paired(entries, "guard", key) if key.startswith("tile") else None
        yield {
            "source": path.name,
            "opt": opt,
            "key": key,
            "bin": stride,
            **distribution([r["wall_ms"] for r in rows], "ms"),
            **{
                name: median(r["phase_ms"][i] for r in rows)
                for i, name in enumerate(("fwd", "bwd", "opt_ms"))
            },
            "peak_mib": data["setup"][key]["peak"] / 2**20,
            "vs_control": rel["speed"],
            "wins": sum(g > 1 for g in rel["groups"]),
            "vs_mx": ratios["speed"] if ratios else "",
            "vs_guard": vs_guard["speed"] if vs_guard else "",
            "guard_wins": sum(g > 1 for g in vs_guard["groups"]) if vs_guard else "",
            "weakest": min(ratios["groups"]) if ratios else "",
            "vs_bins": paired(entries, "bins", key)["speed"]
            if key in ("guard", "other")
            else "",
        }


def profile(path):
    ref = json.loads(path.with_suffix(".json").read_bytes())
    rounds = {}
    for arm, _, rows in graphs(path, "expert"):
        assert ref["history"][arm] == ref["history"]["nv"]
        assert len(ref["history"][arm]) == 24
        calls = defaultdict(list)
        for r in rows:
            calls[r[-1]].append(r)
        assert len(calls) == 12
        for step, call in enumerate(calls.values(), 13):
            names = [clean(r[3]) for r in call]
            costs, gap = interval(call)

            def total(indices, costs=costs):
                return sum(costs[i] for i in indices) / 1000

            quota = [i for i, n in enumerate(names) if "routing_" in n and "Quota" in n]
            selections = sum("CachedQuotaSelect" in n for n in names)
            assert selections % 2 == 0
            passes = selections // 2
            assert len(quota) == (10 if arm == "nv" else 5) * passes
            assert rounds.setdefault(step, passes) == passes
            dy = [i for i, n in enumerate(names) if "DualGradient" in n]
            der = [i for i, n in enumerate(names) if "Derivativedirectionpaired" in n]
            assert len(dy) == 6 and len(der) == 12
            assert sum("GuardedDualGradient" in n for n in names) == (
                0 if arm == "nv" else 6
            )
            yield {
                "arm": arm,
                "step": step,
                "nodes": len(names),
                "repair_rounds": passes,
                "quota_nodes": len(quota),
                "quota_us": total(quota),
                "all_derivative_us": total(der),
                "shared_dy_us": total(dy),
                "gap_us": gap / 1000,
                "graph_us": (sum(costs) + gap) / 1000,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stems", nargs="+")
    p.add_argument("--profile", type=Path)
    args = p.parse_args()
    rows = [
        r
        for stem in args.stems
        for i, opt in enumerate(("adamw", "muon"))
        for r in timings(args.folder / f"{stem}{i}.json", opt)
    ]
    write(args.out, rows)
    if args.profile:
        write(args.out.with_name("profile.csv"), list(profile(args.profile)))
