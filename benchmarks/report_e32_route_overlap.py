"""Rebuild assignment overlap costs from complete updates and node traces."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .compare_masked_updates import paired
from .report_e32_bins import timings
from .report_e32_traces import clean, graphs, write
from .report_masked_profile import interval


def verify(folder, i, run):
    old = json.loads((folder.parent / "products" / f"econfirm{i}.json").read_bytes())
    assert run["meta"] == old["meta"] and run["archive"] == old["archive"]
    assert set(run["history"]) == set(run["variants"])
    if any(k.endswith("_count") for k in run["variants"]):
        assert run["count_tile"] == [512, 2]
    if "rows" in run:
        assert len(run["checks"]) == 5
    for key, h in run["history"].items():
        base = "mx" if key.startswith("mx") else "half"
        assert h == old["history"][base][: len(h)]
        if base == "half":
            assert run["plans"][key]["shared"] == old["plans"][base]["shared"]
        assert run["variants"][key] == old["variants"][base]
        for actual, expected in zip(run.get("checks", []), old["checks"]):
            assert actual["step"] == expected["step"]
            assert actual["scores"][key] == expected["scores"][base]


def updates(folder, stems):
    for stem in stems:
        for i, opt in enumerate(("adamw", "muon")):
            path = folder / f"{stem}{i}.json"
            data = json.loads(path.read_bytes())
            verify(folder, i, data)
            if stem in ("ecombine", "erepeat"):
                assert data["reverse"] == (bool(i) ^ (stem == "ecombine"))
                assert list(data["variants"]) == [
                    "mx",
                    "nv",
                    "mx_side_count",
                    "nv_side_count",
                ]
            for row in timings(path, opt):
                key = row["key"]
                # Compare only the same preparation / routing choice in both formats.
                mx = "mx" + key[2:]
                baseline = mx if mx in data["variants"] else ""
                if key.startswith("mx"):
                    baseline = ""
                rel = paired(data["rows"], baseline, key) if baseline else None
                if rel:
                    assert data["pairs"][baseline + "_to_" + key] == rel
                yield {
                    k: row[k]
                    for k in (
                        "source",
                        "opt",
                        "key",
                        "ms_p50",
                        "ms_p95",
                        "ms_p99",
                        "fwd",
                        "bwd",
                        "opt_ms",
                        "peak_mib",
                        "vs_control",
                        "wins",
                    )
                } | {
                    "reference": baseline,
                    "speed": rel["speed"] if rel else "",
                    "minimum": min(rel["groups"]) if rel else "",
                }


def costs(call, arm):
    accelerated = arm not in ("mx", "nv", "half")
    names = [clean(r[3]) for r in call]
    begin = [i for i, n in enumerate(names) if "routing_flatFlatRows" in n][:30:5]
    stop = [i for i, n in enumerate(names) if "TokenReduce" in n][:6]
    assert len(begin) == len(stop) == 6
    blocks = overlap = 0
    for start, end in zip(begin, stop, strict=True):
        end += 0 if accelerated else 4
        assert names[end + 1].startswith("triton_")
        blocks += call[end][2] - call[start][1]
        # Count actual kernel intersections, excluding idle time in the conditional loop.
        route = [
            (call[i][1], call[i][2])
            for i in range(start, end)
            if "routing_" in names[i]
        ]
        for i in range(start, end):
            if any(
                t in names[i]
                for t in (
                    "situ_edenFused",
                    "PairedSaveGate",
                    "MXFP8PrequantGLUKernel",
                    "PingPongGemm",
                    "MXFP8GemmKernel",
                )
            ):
                overlap += sum(
                    max(0, min(stop_time, call[i][2]) - max(start_time, call[i][1]))
                    for start_time, stop_time in route
                )
    hist = [
        i
        for i, n in enumerate(names)
        if "CountAssignments" in n or "_scatter_gather_elementwise" in n
    ]
    assert len(hist) == 12
    assert sum("CountAssignments" in n for n in names) == (
        12 if arm.endswith("_count") else 0
    )
    assert bool(overlap) == accelerated
    times, gap = interval(call)

    def duration(*parts):
        return (
            sum(
                t
                for n, t in zip(names, times, strict=True)
                if any(part in n for part in parts)
            )
            / 1000
        )

    markers = (
        "GuardedDualGradient",
        "TokenTilewidth",
        "ScatterRow",
        "InputGradientpartials",
    )
    parts = (
        "InputGradientpartials",
        "RoundAxesrounding",
        "GuardedDualGradient",
        "GradientPeaks",
        "DownPeaks",
        "DenseJoint",
        "CorrectedDerivative",
        "TokenTilewidth",
        "ScatterRow",
        "PartnerTilepartner",
        "Restorepartner",
    )
    prep = dict.fromkeys(("shared_us", "routed_us", "qkv_us", "o_us"), "")
    if not arm.startswith("mx"):
        totals = defaultdict(float)
        hits = defaultdict(int)
        owner = None
        for n, ns in zip(names, times, strict=True):
            if any(m in n for m in markers):
                if "GuardedDualGradient" in n:
                    owner = "shared_us"
                elif "InputGradientpartials" in n:
                    assert "head_tiles4" in n or "head_tiles0" in n
                    owner = "qkv_us" if "head_tiles4" in n else "o_us"
                else:
                    owner = "routed_us"
            if any(part in n for part in parts):
                assert owner in prep
                hits[owner] += 1
                totals[owner] += ns / 1000
        assert hits == {"qkv_us": 18, "o_us": 18, "routed_us": 54, "shared_us": 42}, (
            hits
        )
        prep.update(totals)
        prep["nv_backward_prep_us"] = duration(*parts)
        assert abs(sum(totals.values()) - prep["nv_backward_prep_us"]) < 1e-6
    else:
        prep["nv_backward_prep_us"] = ""
    return {
        "nv_products_us": duration(
            "PingPongGemm",
            "situ_eden_adjointHidden",
            "PairedSaveGate",
            "situ_edenFused",
        )
        if not arm.startswith("mx")
        else "",
        **prep,
        "graph_us": (sum(times) + gap) / 1000,
        "transport_through_experts_us": blocks / 1000,
        "product_router_overlap_us": overlap / 1000,
        "count_nodes": len(hist),
        "count_busy_us": sum(times[i] for i in hist) / 1000,
        "quota_rounds": sum("CachedQuotaSelect" in n for n in names) // 2,
    }


def traces(folder, raw, stems):
    same = {}
    for stem in stems:
        for i in (0, 1):
            name = f"{stem}{i}"
            data = json.loads((folder / (name + ".json")).read_bytes())
            verify(folder, i, data)
            for arm, _, rows in graphs(raw / (name + ".sqlite"), "expert"):
                assert len(data["history"][arm]) == 24
                calls = defaultdict(list)
                for row in rows:
                    calls[row[-1]].append(row)
                assert len(calls) == 12
                for step, call in enumerate(calls.values(), 13):
                    stats = costs(call, arm)
                    key = (i, arm.startswith("mx"), step)
                    assert (
                        same.setdefault(key, stats["quota_rounds"])
                        == stats["quota_rounds"]
                    )
                    yield dict(source=name, arm=arm, step=step, **stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--runs", nargs="+", default=["eroutes", "ecombine", "erepeat"])
    p.add_argument("--traces", nargs="+", default=["prod", "etrace"])
    args = p.parse_args()
    write(args.folder / "updates.csv", list(updates(args.folder, args.runs)))
    if args.raw:
        write(
            args.folder / "profile.csv",
            list(traces(args.folder, args.raw, args.traces)),
        )
