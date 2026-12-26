"""Audit D512 ordered reductions and QKV fusion against the verified panel runs."""

import csv
import json
from pathlib import Path

from . import report_d512_adjoint as panels
from . import trace_d512_update as trace
from . import train_d512_rotary as rotary

study = panels.study
root = study.ROOT / "update"
ordered = rotary.prior
digest = panels.digest


def source(mod):
    return digest(Path(mod.__file__))


def algorithms(row):
    return [(s["algos"], s["selected"]) for s in row["solver"]]


def audit(name):
    refpath = study.ROOT.parent / (name + ".json")
    ref, plans, hashes = study.frozen.load(refpath, study.ROOT / "trials" / name)
    panels.audit_step(refpath, ref, plans, hashes)
    control = panels.root / "lt" / refpath.name
    original = json.loads(control.read_text())
    if name != "d512-m8-1":
        traced = json.loads((root / "trace" / refpath.name).read_text())
        if (
            traced["control"] != digest(control)
            or traced["source"] != source(trace)
            or traced["board"] != original["board"]
            or sorted(traced["seen"]) != ["mx", "nv"]
            or traced["verified"]
            != {k: v["end"] for k, v in original["models"].items()}
        ):
            raise ValueError(("Trace mismatch", name))
    solver = None
    for stage in ("ordered", "rotary"):
        path = root / stage / "lt" / refpath.name
        row = json.loads(path.read_text())
        result = panels.old.timings(name, path, ref, plans, hashes)
        if solver is None:
            solver = algorithms(row)
        if (
            algorithms(row) != solver
            or row["panel_control"] != digest(control)
            or row["embedding_driver"] != source(ordered)
            or row["embedding_source"] != source(ordered.embedding)
            or row["setup"]["embedding"] != [1, 32]
            or row["setup"].get("rotary_pack", False) != (stage == "rotary")
            or (
                stage == "rotary"
                and (
                    row["rotary_source"] != source(rotary.op)
                    or row["rotary_driver"] != source(rotary)
                )
            )
            or any(
                row[k] != original[k]
                for k in (
                    "panel_driver",
                    "selection",
                    "prior",
                    "tokens",
                    "frozen",
                    "board",
                )
            )
            or any(
                row["models"][fmt][k] != original["models"][fmt][k]
                for fmt in ("mx", "nv")
                for k in ("init", "rng", "scores", "end", "plans")
            )
        ):
            raise ValueError(("Update mismatch", path))
        result.update(
            test=stage,
            passes=result["min_group"] >= 1.30,
            same_solver_as_panel=solver == algorithms(original),
            mx_peak_mib=row["models"]["mx"]["peak_mib"],
            nv_peak_mib=row["models"]["nv"]["peak_mib"],
        )
        yield result


def run():
    rows = [row for name in panels.old.CASES for row in audit(name)]
    with (root / "steps.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
