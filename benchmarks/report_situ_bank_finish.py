"""Audit each training history, score, control, phase and paired timing group."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from . import check_situ_bank_finish as restart
from . import compare_situ_bank_finish as trial
from .report_nvfp4_tail import write
from .report_situ_h128_learning import load
from .score_nvfp4_goal import quantile

PHASES = ("forward", "backward", "optimizer")
KEYS = trial.KEYS


def archived(root, name):
    """Check the exact historical artifact, including its original source map."""
    manifest = json.loads((trial.ROOT / "archive_sha256.json").read_bytes())
    raw = (root / Path(name).name).read_bytes()
    if sha256(raw).hexdigest() != manifest[name]:
        raise ValueError(f"Changed historical bank record {name}")
    return json.loads(raw)


def audit(d, opt, *, archive_root=None):
    assert d["opt"] == opt and d["seed"] == 711
    if archive_root is not None:
        assert d == archived(archive_root, f"{opt}.json")
    else:
        assert d["sources"] == trial.sources()
    files = trial.packed.paths(opt, 711)
    refs = {k: load(files[k]) for k in ("fresh", "delayed")}
    assert d["controls"] == {k: trial.control.signature(files[k]) for k in refs}
    for ref in refs.values():
        assert all(
            d[k] == ref[k]
            for k in ("opt", "seed", "device", "init", "torch", "data", "validation")
        )
    assert (
        len(d["equal"]) == 5
        and len(set(d["equal"])) == 1
        and d["equal"][0] > 1_000_000_000
    )
    for name in (*trial.test.old.train.inline.ROLES, "shared_dx", "shared_output"):
        assert d["counts"][name] >= 4
    assert len(d["rows"]) == 48
    reverse = opt == "muon"
    offset = {key: 100 for key in KEYS}
    observed = {k: [d["setup"][k]["native"]] for k in KEYS}
    for i in range(4):
        rows = d["rows"][i * 12 : (i + 1) * 12]
        for r, k in zip(rows, trial.order(i, reverse), strict=True):
            offset[k] += 100
            assert (r["key"], r["group"], r["step"]) == (k, i, offset[k])
            assert len(r["phase_ms"]) == 3
            assert all(
                0 < v < math.inf for v in (r["gpu_ms"], r["wall_ms"], *r["phase_ms"])
            )
            observed[k].append(r["native"])
    for k in KEYS:
        ref = refs["fresh" if k == "fresh" else "delayed"]
        assert offset[k] == 1700 and d["history"][k] == ref["history"][:1700]
        assert observed[k] == [s["native"] for s in ref["fixed"][:17]]
        assert d["setup"][k]["seconds"] > 0 and d["setup"][k]["allocated"] > 0


def timings(d):
    for k in KEYS:
        vals = [x for x in d["rows"] if x["key"] == k]
        for clock in ("wall_ms", "gpu_ms", *PHASES):
            v = [
                x[clock] if clock not in PHASES else x["phase_ms"][PHASES.index(clock)]
                for x in vals
            ]
            yield {
                "opt": d["opt"],
                "arm": k,
                "measurement": clock,
                "n": len(v),
                "p50_ms": median(v),
                "p95_ms": quantile(v, 0.95),
                "p99_ms": quantile(v, 0.99),
                "targets_s": 32768000 / mean(v) if clock not in PHASES else "",
                **{f"group{i + 1}": median(v[4 * i : 4 * i + 4]) for i in range(4)},
            }


def comparisons(rows):
    index = {(r["arm"], r["measurement"]): r for r in rows}
    for base, key in (
        ("fresh", "current"),
        ("fresh", "grouped"),
        ("current", "grouped"),
    ):
        for clock in ("wall_ms", "gpu_ms", *PHASES):
            a, b = index[base, clock], index[key, clock]
            ratios = [a[f"group{i + 1}"] / b[f"group{i + 1}"] for i in range(4)]
            yield {
                "opt": a["opt"],
                "control": base,
                "candidate": key,
                "measurement": clock,
                "paired": median(ratios),
                "pooled": a["p50_ms"] / b["p50_ms"],
                "saved_us": 1000 * (a["p50_ms"] - b["p50_ms"]),
                "wins": sum(r > 1 for r in ratios),
                **{f"group{i + 1}": r for i, r in enumerate(ratios)},
            }


def report(root, *, archive=False):
    times = []
    ratios = []
    for card, opt in enumerate(("adamw", "muon")):
        data = load(root / f"{opt}.json")
        audit(data, opt, archive_root=root if archive else None)
        check = (
            archived(root, f"resume{card}.json")
            if archive
            else load(root / f"resume{card}.json")
        )
        assert check["driver"] == trial.control.signature(Path(restart.__file__))
        assert all(
            check[k] == data[k]
            for k in ("opt", "seed", "device", "data", "validation", "torch", "sources")
        )
        assert (
            check["checked_steps"] == [100, 101, 108] and check["forced_repairs"] == 8
        )
        assert (
            check["equal_bytes_per_check"] == data["equal"][0]
            and check["checkpoint_bytes"] > 1_000_000_000
        )
        rows = list(timings(data))
        times.extend(rows)
        ratios.extend(comparisons(rows))
    write(root / "timings.csv", times)
    write(root / "ratios.csv", ratios)
    for r in ratios:
        if r["measurement"] == "wall_ms":
            print(
                r["opt"], r["control"], r["candidate"], round(r["paired"], 6), r["wins"]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=trial.ROOT)
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Verify pinned historical records instead of a current-source rerun",
    )
    args = parser.parse_args()
    report(args.root, archive=args.archive)
