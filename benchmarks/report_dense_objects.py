"""Reconcile CuTe object reloads with D512 schedules and 1,500-step references."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import median
from struct import pack

from .report_encoder_deployment import OPTS, ROOT, read, verify, write

TRACES = ("reference", "cold", "hot")
RUNS = {"disabled": ("refRun", "ref2Run"), "reuse": ("warmRun", "nextRun")}
KINDS = ("mx", "nv")
LOAD = ("object_load", "capacity_load")
COMPILER = (
    "cute_compile",
    "cute_preprocess",
    "cute_ir",
    "cute_backend",
    "cute_passes",
    "engine",
    "entry",
)


def check_run(row, live, kind):
    assert row["pid"] > 0 and row["pid"] != live["pid"]
    for key in ("kind", "opt", "torch", "device", "width", "init"):
        assert row[key] == live[key]
    assert row["history"] == live["history"][:12]
    assert row["fx_hits"] == 2 and not row["counts"]
    if kind == "mx":
        assert row["bindings"] == live["bindings"]
    else:
        for a, b in zip(row["bindings"], live["bindings"], strict=True):
            assert a["key"] == b["key"] and a["plan"] == b["plan"]
            assert a["trials"] == 0
    assert (
        0
        < row["build_and_bind"]
        < row.get("startup", row.get("prepare_ns", 0) / 1e9)
        < math.inf
    )


def profile(row, phase, builds):
    ns = row["exclusive_ns"]
    assert sum(ns.values()) == row["prepare_ns"] and min(ns.values()) >= 0
    assert row["calls"]["graph_lookup"] == 2
    hits = row["stats"].get("hits", 0)
    expected = builds - hits
    assert row["build_count"] == len(row["builds"]) == expected
    assert row["calls"]["cute_passes"] == len(row["cute_requests"]) == expected
    assert sum(row["calls"].get(k, 0) for k in LOAD) == hits
    assert all(not r["hit"] and r["elapsed_ns"] > 0 for r in row["builds"])
    excluded = [(m, c) for m, c, eligible in row["operands"] if not eligible]
    assert (
        sorted(excluded)
        == [("benchmarks.d512_embedding", "Ordered")]
        + [("benchmarks.tail_fast_rope", "Rotary")] * 2
    )

    def total(keys):
        return sum(ns.get(k, 0) for k in keys) / 1e9

    return {
        "optimizer": row["opt"],
        "precision": row["kind"],
        "phase": phase,
        "builds": expected,
        "hits": row["stats"].get("hits", 0),
        "exports": row["stats"].get("exports", 0),
        "setup_s": row["prepare_ns"] / 1e9,
        "compiler_s": total(COMPILER),
        "object_load_s": total(LOAD),
        "torch_s": total(("dynamo", "graph_lookup", "inductor")),
        "fingerprint_s": total(("fingerprint",)),
        "other_s": total(
            set(ns)
            - set(
                COMPILER + LOAD + ("dynamo", "graph_lookup", "inductor", "fingerprint")
            )
        ),
    }


def check_full(row, live):
    assert row["score"] == live["score"]
    assert (
        row["history_digest"]
        == sha256(b"".join(pack("=3d", *v) for v in live["history"])).hexdigest()
    )
    windows = row["windows"]
    assert [v[0] for v in windows] == list(range(105, 1501, 93))
    for _, wall, gpu in windows:
        assert 0 < gpu * 93 / 1000 <= wall * 1.01 < math.inf
    assert 0 <= row["seconds"] - sum(v[1] for v in windows) < 0.1


def measure(logs, d, opt):
    profiles, timing = [], []
    assert len({r["pid"] for r in logs.values()}) == len(logs) == 14
    for k in KINDS:
        live = d["live"][k]
        builds = logs[f"reference.{k}"]["build_count"]
        cached = builds - 3
        assert cached > 0
        for phase in (*TRACES, *RUNS["disabled"], *RUNS["reuse"]):
            row = logs[f"{phase}.{k}"]
            check_run(row, live, k)
            if phase == "cold":
                # The first Muon run (MX) also fills both shared optimizer objects.
                shared = 2 if opt == "muon" and k == "nv" else 0
                expected = {"builds": cached - shared, "exports": cached - shared}
                if shared:
                    expected["hits"] = shared
                assert row["stats"] == expected
            elif phase in ("reference", *RUNS["disabled"]):
                assert row["stats"] == {}
            else:
                assert row["stats"] == {"hits": cached}
            if phase in TRACES:
                profiles.append(profile(row, phase, builds))
            else:
                check_full(row, live)
    for mode, phases in RUNS.items():
        for phase in (*phases, "median"):
            row = {"optimizer": opt, "mode": mode, "run": phase}
            for k in KINDS:
                runs = [
                    logs[f"{p}.{k}"] for p in (phases if phase == "median" else [phase])
                ]
                row[k + "_startup_s"] = median(r["startup"] for r in runs)
                row[k + "_updates_s"] = median(r["seconds"] for r in runs)
                row[k + "_total_s"] = median(r["startup"] + r["seconds"] for r in runs)
            row["loop"] = row["mx_updates_s"] / row["nv_updates_s"]
            row["including_startup"] = row["mx_total_s"] / row["nv_total_s"]
            timing.append(row)
    return profiles, timing


def report(folder=ROOT, inputs=None):
    dest = folder / "objects"
    dest.mkdir(exist_ok=True)
    profiles, timings = [], []
    for board, opt in enumerate(OPTS):
        d = read(folder / f"d512-{opt}.json")
        verify(d, 512, opt)
        path = dest / f"{opt}.json"
        if inputs:
            logs = {
                f"{phase}.{k}": read(inputs / f"{phase}{board}{k}.json")
                for phase in (*TRACES, *RUNS["disabled"], *RUNS["reuse"])
                for k in KINDS
            }
        else:
            logs = read(path)
        p, t = measure(logs, d, opt)
        profiles.extend(p)
        timings.extend(t)
        if inputs:
            path.write_text(
                json.dumps(logs, allow_nan=False, separators=(",", ":")) + "\n"
            )
    write(dest / "profiles.csv", profiles)
    write(dest / "timings.csv", timings)
    return profiles, timings


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--inputs", type=Path)
    a = p.parse_args()
    report(a.folder, a.inputs)
