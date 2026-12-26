"""Audit E32 paired training and attribute the hard repair loops in graph traces."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from .report_e32_traces import clean, graphs, write
from .report_masked_profile import interval

ROOT = Path("docs/nvfp4_goal")
OUT = ROOT / "masked_e32/stack/repair"
CONTROL = ROOT / "masked_dense/refresh/rounding"
BASE = {"mx_repair": "mx_fast", "nv_repair": "nv_inline"}
KEYS = [*BASE.values(), *BASE]


def step(rows):
    names = [clean(r[3]) for r in rows]

    def find(suffix):
        return [i for i, k in enumerate(names) if k.endswith(suffix)]

    prices = find("selectionWarpQuantileKernel")
    checks = find("selectionConditionKernel")
    quotas = find("selectionQuotaKernel") + find("quota_cachedCachedQuotaSelect")
    columns = find("sequenceFixedColumns")
    flat = find("flatFlatRows")
    assert len(prices) == 30 and len(columns) == len(flat) == 60
    assert len(quotas) == 10 * (len(checks) - 12)
    times, gap = interval(rows)

    def total(indices):
        return sum(times[i] for i in indices) / 1e6

    repair = set()
    loads = set()
    span = 0
    # The initial assignment precedes the two graph conditions (early, late).
    # End at the final condition, before the capacity assertion and metadata.
    for i in range(0, 30, 5):
        end = prices[i + 5] if i + 5 < 30 else len(rows)
        conditions = [x for x in checks if prices[i] < x < end]
        select = next(
            x
            for x in range(prices[i + 4], conditions[0])
            if names[x].endswith("topkSelectRows")
        )
        loads.update(range(select + 1, conditions[0]))
        first, last = conditions[0], conditions[-1]
        repair.update(range(first, last + 1))
        span += rows[last][2] - rows[first][1]
    assert set(quotas) <= repair
    assert not (set(flat + columns) & repair)
    return {
        "kernels": len(rows),
        "rounds": len(checks) - 12,
        "repair_kernels": len(repair),
        "graph_ms": (sum(times) + gap) / 1e6,
        "gap_ms": gap / 1e6,
        "sinkhorn_ms": total(columns + flat),
        "initial_loads_ms": total(loads),
        "repair_span_ms": span / 1e6,
        "repair_active_ms": total(repair),
        "quota_ms": total(quotas),
        "repair_other_ms": total(repair - set(quotas)),
    }


def trace(path):
    results = {}
    for arm, _, rows in graphs(path, "updated"):
        calls = defaultdict(list)
        for row in rows:
            calls[row[-1]].append(row)
        assert len(calls) == 12
        entries = [step(r) for r in calls.values()]
        print(arm, {k: round(mean(v[k] for v in entries), 4) for k in entries[0]})
        results[arm] = entries
    return results


def timing(folder, board):
    from .compare_masked_updates import order, paired
    from .report_e32_stack import distribution

    orig = json.loads((CONTROL / f"e32rnd{board}.json").read_bytes())
    record = json.loads((folder / f"e32repair{board}.json").read_bytes())
    for k in ("ref", "grouped", "tokens", "chosen", "steps", "dense_counts", "screen"):
        assert record[k] == orig[k]
    assert record["counts"] == {
        k: orig["counts"]["nv_inline"] for k in ("nv_inline", "nv_repair")
    }
    rows = record["rows"]
    assert [r["key"] for r in rows] == [
        k for i in range(4) for k in order(KEYS, i, bool(board))
    ]
    for a, b in combinations(KEYS, 2):
        assert record["pairs"][f"{a}_to_{b}"] == paired(rows, a, b)
    for k in KEYS:
        ref = BASE.get(k, k)
        assert (
            len(record["history"][k]) == 524
            and record["history"][k] == orig["history"][ref]
        )
        for check, baseline in zip(record["checks"], orig["checks"], strict=True):
            assert (
                check["step"] == baseline["step"]
                and check["scores"][k] == baseline["scores"][ref]
            )
        samples = [r for r in rows if r["key"] == k]
        assert [(r["group"], r["step"]) for r in samples] == [
            (i // 4, 44 + 32 * i) for i in range(16)
        ]
        row = {"board": board, "arm": k}
        for field in ("wall_ms", "gpu_ms"):
            row.update(distribution([r[field] for r in samples], field))
        for i, field in enumerate(("fwd_ms", "bwd_ms", "update_ms")):
            row.update(distribution([r["phase_ms"][i] for r in samples], field))
        for field in ("resident", "peak"):
            row[field + "_MiB"] = record["setup"][k][field] / 2**20
        vs = paired(rows, "mx_repair" if k in BASE else "mx_fast", k)
        gain = paired(rows, ref, k)
        row.update(
            vs_mx=vs["speed"],
            vs_old=gain["speed"],
            groups_won=sum(x > 1 for x in gain["groups"]),
        )
        print(
            board,
            k,
            *(
                round(row[f], 5)
                for f in ("wall_ms_p50", "fwd_ms_p50", "vs_mx", "vs_old", "groups_won")
            ),
        )
        yield row


def main(folder, out, traces):
    out.mkdir(parents=True, exist_ok=True)
    write(out / "updates.csv", [r for i in range(2) for r in timing(folder, i)])
    if traces is None:
        return
    rows = []
    for board in range(2):
        before = trace(traces / f"newtrace{board}.sqlite")
        after = trace(traces / f"repairtrace{board}.sqlite")
        for k, old in BASE.items():
            for j, (a, b) in enumerate(zip(before[old], after[k], strict=True), 13):
                assert a["rounds"] == b["rounds"]
                assert (
                    a["kernels"] - b["kernels"]
                    == a["repair_kernels"] - b["repair_kernels"]
                )
                rows.extend(
                    [
                        dict(board=board, arm=arm, step=j, **r)
                        for arm, r in ((old, a), (k, b))
                    ]
                )
    write(out / "profile.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--traces", type=Path)
    a = p.parse_args()
    main(a.root, a.out, a.traces)
