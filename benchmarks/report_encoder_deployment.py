"""Audit fresh training schedules and separate search, reload and update costs."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import median

from . import report_dense_eden_stack as dense
from . import report_tuned_e128 as routed
from .report_e32_stack import distribution
from .report_masked_e128 import OPTS, write

ROOT = Path("docs/nvfp4_goal/tuned_encoders/deployment")
WIDTHS = {512: "D512", 1024: "D1024", 768: "E128"}
MEASURED = 1488


def read(path):
    return json.loads(path.read_bytes())


def digest(obj):
    return sha256(json.dumps(obj, allow_nan=False).encode()).hexdigest()


def reference(width, opt):
    data = routed.ROOT / "depth8" if width == 768 else dense.reference_dir(width, opt)
    return read(data / f"{opt}742.json")


def collect(folder, width):
    if width == 768:
        data = routed.collect_search(folder)
    else:
        data = {k: read(folder / f"{k}.json") for k in ("nv", "mx")}
        data["trials"] = dense.collect(folder)
    kinds = ["mx", "nv"] + (["publication"] if width == 768 else [])
    data["setup"] = {k: read(folder / f"{k}.setup.json") for k in kinds}
    data["live"] = {k: read(folder / f"{k}.live.json") for k in ("mx", "nv")}
    return data


def verify_dense(d, width):
    mx = d["mx"]
    assert set(mx) == {"situ", "qkv", "out"}
    for role, part in mx.items():
        rows = part["rows"]
        assert len(rows) == (3 if role == "situ" else 8)
        assert len({digest(r["config"]) for r in rows}) == len(rows)
        for r in rows:
            assert len(r["ms"]) == (3 if role == "situ" else 7)
            assert all(0 < x < math.inf for x in r["ms"])
            if role == "situ":
                assert len(r["scores"]) == 4 and all(
                    c > 0.85 and 0 <= err < 0.6 for c, err in r["scores"]
                )
        if role == "situ":
            best = min(rows, key=lambda r: r["ms"][2])
        else:
            best = min(rows, key=lambda r: median(r["ms"]))
        assert best["config"] == part["plan"]
    assert d["live"]["mx"]["bindings"] == mx
    nv = d["nv"]
    depth = 6 if width == 512 else 8
    assert [r["key"] for r in nv] == ["qkv", "out", "situ"] * depth
    for i, (a, b) in enumerate(zip(nv, d["live"]["nv"]["bindings"], strict=True)):
        assert a["key"] == b["key"]
        assert a["plan"] == b["plan"] == nv[i % 3]["plan"]
        assert a["trials"] == (32 if i < 3 else 0) and b["trials"] == 0
        assert min(a["seconds"], b["seconds"]) >= 0
        rows = d["trials"][a["key"]]
        assert len(rows) == 32 and all(
            r["status"] == "ok" and 0 < r["ms"] < math.inf for r in rows
        )
        assert a["plan"] in [r["config"] for r in rows]
        if width == 1024 and a["key"] != "situ":
            dense.check_retention(a, reload=i >= 3)
            dense.check_retention(b)
            assert b["phases"] == nv[3 + i % 3]["phases"]
    counts = d["live"]["nv"]["counts"]
    assert counts["situ"] == depth and counts["projections"] == 2 * depth


def verify_routed(d, opt):
    list(routed.verify_search(d, opt))
    for k, roles in routed.LIMITS.items():
        arm = d["live"][k]
        routed.check_bindings(arm["bindings"], d, k)
        for role, n in roles.items():
            assert d[k][role]["trials"] == n
    nv = d["live"]["nv"]
    assert (
        nv["writer"]
        == nv["empty"]
        == {"plan": {"publication": "grouped", "backward": "panel"}, "hit": False}
    )
    assert nv["publication"] == {
        "plan": d["publication"]["selection"]["plan"],
        "hit": True,
    }
    assert "writer" not in d["live"]["mx"]
    for role in ("qkv", "shared", "routed", "shared_dx", "shared_output"):
        assert nv["counts"][role] == 8
    for role in ("mx_dx", "mx_output"):
        assert d["live"]["mx"]["counts"][role] == 8


def verify(d, width, opt):
    ref = reference(width, opt)
    steps = {"mx", "nv"} | ({"publication"} if width == 768 else set())
    assert set(d["setup"]) == steps and set(d["live"]) == {"mx", "nv"}
    pids = set()
    for kind, r in [*d["setup"].items(), *d["live"].items()]:
        assert (r["kind"], r["width"], r["opt"]) == (kind, width, opt)
        assert r["device"] == ref["device"] and r["torch"] == ref["torch"]
        assert r["pid"] > 0 and r["pid"] not in pids
        pids.add(r["pid"])
        assert 0 < r["seconds"] < math.inf and r["peak"] > 0
        assert len(bytes.fromhex(r["source"])) == 32
    for kind, receipt in d["setup"].items():
        assert receipt["result_hash"] == digest(d[kind])
        assert receipt["source"] == d["setup"]["nv"]["source"]
    for kind, arm in d["live"].items():
        assert arm["commission_source"] == d["setup"][kind]["source"]
        assert arm["source"] == d["live"]["mx"]["source"]
        assert arm["step"] == 1500 and arm["seed"] == 742
        assert all(arm[k] == ref[k] for k in ("data", "validation", "init"))
        letter = "A" if kind == "mx" else "B"
        assert arm["history"] == ref["history"][letter][:1500]
        assert arm["score"] == next(
            r["native"] for r in ref["rows"] if r["arm"] == letter and r["step"] == 1500
        )
        assert 0 < arm["resident"] <= min(arm["setup_peak"], arm["peak"])
        assert 0 < arm["build_and_bind"] < arm["startup"] < math.inf
        windows = arm["windows"]
        assert [w["step"] for w in windows] == list(range(105, 1501, 93))
        assert 0 <= arm["seconds"] - sum(w["seconds"] for w in windows) < 0.1
        for w in windows:
            assert 0 < w["gpu_ms"] < math.inf and 0 < w["seconds"] < math.inf
            assert w["gpu_ms"] * 93 / 1000 <= w["seconds"] * 1.01
    if width == 768:
        verify_routed(d, opt)
    else:
        verify_dense(d, width)


def crossover(mx, nv, goal):
    """First sustained update count under a constant post-warmup rate."""
    gain = (mx["seconds"] - goal * nv["seconds"]) / MEASURED
    if gain <= 0:
        return None
    return 12 + max(0, math.ceil((goal * nv["setup"] - mx["setup"]) / gain))


def measures(d, width, opt):
    base = {"model": WIDTHS[width], "optimizer": opt}
    phases = []
    for kind, arm in d["live"].items():
        row = {
            **base,
            "precision": kind,
            "module_search_s": d["setup"][kind]["seconds"],
            "writer_search_s": d["setup"]["publication"]["seconds"]
            if width == 768 and kind == "nv"
            else 0,
            "startup_s": arm["startup"],
            "build_and_bind_s": arm["build_and_bind"],
            "updates_s": arm["seconds"],
            "resident_mib": arm["resident"] / 2**20,
            "setup_peak_mib": arm["setup_peak"] / 2**20,
            "update_peak_mib": arm["peak"] / 2**20,
            "loss": arm["score"][0],
            "accuracy": arm["score"][1],
        }
        for field in ("wall_ms", "gpu_ms"):
            series = [
                w["seconds"] * 1000 / 93 if field == "wall_ms" else w["gpu_ms"]
                for w in arm["windows"]
            ]
            row.update(distribution(series, field))
        phases.append(row)
    costs = []
    modes = ["reuse", "search"]
    if (
        width == 768
        and d["live"]["nv"]["writer"]["plan"] == d["live"]["nv"]["publication"]["plan"]
    ):
        modes.append("search_with_writer")
    for mode in modes:
        arms = {}
        for k, r in d["live"].items():
            overhead = r["startup"]
            if mode != "reuse":
                overhead += d["setup"][k]["seconds"]
            if mode == "search_with_writer" and k == "nv":
                overhead += d["setup"]["publication"]["seconds"]
            arms[k] = {"seconds": r["seconds"], "setup": overhead}
        mx, nv = arms["mx"], arms["nv"]
        row = {
            **base,
            "mode": mode,
            "mx_setup_s": mx["setup"],
            "nv_setup_s": nv["setup"],
            "steady": mx["seconds"] / nv["seconds"],
            "parity_updates": crossover(mx, nv, 1),
            "target_updates": crossover(mx, nv, 1.25),
        }
        for n in (1500, 3000, 15000, 50000):
            for k, a in arms.items():
                row[f"{k}_{n}_s"] = a["setup"] + a["seconds"] * (n - 12) / MEASURED
            row[f"speed_{n}"] = row[f"mx_{n}_s"] / row[f"nv_{n}_s"]
        costs.append(row)
    return phases, costs


def profile_row(d, log, width, opt, kind):
    arm = d["live"][kind]
    assert log["kind"] == kind and log["opt"] == opt and log["width"] == width
    assert log["device"] == arm["device"] and log["torch"] == arm["torch"]
    assert log["pid"] != arm["pid"] and log["history"] == arm["history"][:12]
    assert log["counts"] == arm["counts"] and log["init"] == arm["init"]
    if width == 768:
        routed.check_bindings(log["bindings"], d, kind)
        if kind == "nv":
            assert log["writer"] == arm["writer"]
    elif kind == "nv":
        for a, b in zip(log["bindings"], arm["bindings"], strict=True):
            assert a["key"] == b["key"] and a["plan"] == b["plan"] and a["trials"] == 0
    else:
        assert log["bindings"] == arm["bindings"]
    steps = log["steps"]
    assert [r["step"] for r in steps] == list(range(1, 13))
    last = 0
    for r in steps:
        assert len(r["phases"]) == 3 and all(0 < v < math.inf for v in r["phases"])
        assert last <= r["start"] < r["end"] and r["end"] - r["start"] == r["seconds"]
        last = r["end"]
    residual = log["startup"] - log["before_warmup"] - sum(s["seconds"] for s in steps)
    assert 0 <= residual < 0.2 and 0 < log["build_and_bind"] <= log["before_warmup"]
    assert all(
        math.isfinite(v) and v >= 0 for vs in log["compiler"].values() for v in vs
    )
    return {
        "model": WIDTHS[width],
        "optimizer": opt,
        "precision": kind,
        "startup_s": log["startup"],
        "build_bind_s": log["build_and_bind"],
        "pre_step_s": log["before_warmup"],
        "first_s": steps[0]["seconds"],
        "first_f_s": steps[0]["phases"][0],
        "first_b_s": steps[0]["phases"][1],
        "first_opt_s": steps[0]["phases"][2],
        "other_warm_s": sum(s["seconds"] for s in steps[1:8]),
        "capture_and_replay_s": steps[8]["seconds"],
        "three_replays_s": sum(s["seconds"] for s in steps[9:]),
        "other_s": residual,
    }


def profiles(folder=ROOT, inputs=None):
    rows = []
    for width, board in ((512, 0), (1024, 1), (768, 0)):
        opt = OPTS[board]
        ident = f"{WIDTHS[width].lower()}-{opt}"
        d = read(folder / f"{ident}.json")
        verify(d, width, opt)
        for k in ("mx", "nv"):
            path = folder / f"{ident}-{k}.startup.json"
            source = (
                (inputs / f"{width}-{board}" / f"{k}.profile.json") if inputs else path
            )
            profile = read(source)
            rows.append(profile_row(d, profile, width, opt, k))
            if inputs:
                path.write_bytes(source.read_bytes())
    write(folder / "startup.csv", rows)
    return rows


def report(folder=ROOT, inputs=None):
    phases, rows = [], []
    pending = []
    for w, model in WIDTHS.items():
        for board, opt in enumerate(OPTS):
            path = folder / f"{model.lower()}-{opt}.json"
            d = collect(inputs / f"{w}-{board}", w) if inputs else read(path)
            verify(d, w, opt)
            times, costs = measures(d, w, opt)
            phases.extend(times)
            rows.extend(costs)
            if inputs:
                pending.append((path, d))
    folder.mkdir(parents=True, exist_ok=True)
    for path, d in pending:
        path.write_text(json.dumps(d, allow_nan=False, separators=(",", ":")) + "\n")
    write(folder / "timings.csv", phases)
    write(folder / "budgets.csv", rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--inputs", type=Path)
    a = p.parse_args()
    for row in report(a.folder, a.inputs):
        print(
            row["model"],
            row["optimizer"],
            row["mode"],
            round(row["speed_1500"], 3),
            row["parity_updates"],
            row["target_updates"],
        )

    profiles(a.folder, a.inputs)
