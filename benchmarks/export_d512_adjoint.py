"""Export just the CUDA graph counters and the SiTU kernel timeline."""

import argparse
import csv
import json
import sqlite3
from pathlib import Path

from . import profile_d512_adjoint as profile
from .report_d512_adjoint import digest, root


def timeline(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        query = """SELECT n.text AS phase, k.start AS start_ns, k.end-k.start AS duration_ns,
        k.gridX, k.gridY, k.blockX, k.registersPerThread, s.value AS name
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
        JOIN NVTX_EVENTS n ON k.start BETWEEN n.start AND n.end
        WHERE n.text IN ('mx/forward','mx/backward','prior/forward','prior/backward',
        'nv/forward','nv/backward') ORDER BY k.start"""
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(query)]


def counters(path):
    with path.open() as f:
        rows = csv.DictReader(f)
        units = next(rows)
        factors = {"byte": 1, "Kbyte": 1000, "Mbyte": 10**6, "Gbyte": 10**9}
        graphs = [row for row in rows if row["Kernel Name"] == "graph"]
    phases = [
        f"{name}/{phase}"
        for name in ("mx", "prior", "nv")
        for phase in ("forward", "backward")
    ]
    data = []
    for phase, r in zip(phases, graphs, strict=True):
        if float(r["profiler__replayer_passes"]) != 1:
            raise ValueError("Expected one counter pass")
        record = {"phase": phase, "graph_id": r["ID"]}
        for key in (
            "dram__bytes_op_read.sum",
            "dram__bytes_op_write.sum",
            "lts__t_bytes.sum",
        ):
            record[key] = round(float(r[key]) * factors[units[key]])
        data.append(record)
    return data


def export(name, db, info, ncu):
    arm = root / (name + ".json")
    cfg = json.loads(arm.read_text())
    meta = json.loads(info.read_text())
    if meta["source"] != digest(Path(profile.__file__)) or meta["selection"] != digest(
        arm
    ):
        raise ValueError("Different profiler or measurement")
    rows = timeline(db)
    bytes_ = counters(ncu)
    if list(dict.fromkeys(r["phase"] for r in rows)) != [r["phase"] for r in bytes_]:
        raise ValueError("Unmatched graphs")
    for label, count in (("prior", 1), ("nv", cfg["tokens"] // cfg["policy"][0])):
        ops = [
            r
            for r in rows
            if r["phase"] == label + "/backward"
            and any(s in r["name"] for s in ("Hidden", "Derivative"))
        ]
        if len(ops) != count * 2 or not all(
            ("Derivative" if i % 2 else "Hidden") in r["name"]
            for i, r in enumerate(ops)
        ):
            raise ValueError("Missing panel launches")
        print(label, "hidden+derivative us", sum(o["duration_ns"] for o in ops) / 1000)
    for key, records in (("timeline", rows), ("counters", bytes_)):
        path = root / "trace" / f"{name}-{key}.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    (root / "trace" / arm.name).write_bytes(info.read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    for key in ("db", "info", "ncu"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    export(a.name, a.db, a.info, a.ncu)
