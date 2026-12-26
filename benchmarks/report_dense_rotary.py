"""Verify dense QKV fusion in complete training updates at both capture orders."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from benchmarks.archive_sources import same_revision

from .report_dense_rounding import DEST as REF
from .report_e32_stack import distribution
from .report_e32_traces import write

ROOT = REF.parent / "rotary"
KEYS = ("mx", "nv", "tile1")


def timing(folder, board, name):
    from .compare_masked_updates import order, paired

    raw = (REF / f"cfrnd512_{board}.json").read_bytes()
    ref = json.loads(raw)
    doc = json.loads((folder / f"{name}{board}.json").read_bytes())
    assert doc["archive"] == sha256(raw).hexdigest() and doc["opt"] == ref["opt"]
    for file, digest in doc["source"].items():
        assert same_revision(
            file, digest, sha256((Path("benchmarks") / file).read_bytes()).hexdigest()
        )
    assert doc["counts"] == {
        "mx": {},
        "nv": ref["counts"]["both"],
        "tile1": dict(ref["counts"]["both"], rotary=6),
    }
    reverse = bool(board) ^ (name == "denserepeat")
    assert doc["reverse"] == reverse
    rows = doc["rows"]
    assert [r["key"] for r in rows] == [
        k for g in range(4) for k in order(KEYS, g, reverse)
    ]
    for a, b in combinations(KEYS, 2):
        assert doc["pairs"][f"{a}_to_{b}"] == paired(rows, a, b)
    for k in KEYS:
        tag = "mx" if k == "mx" else "both"
        assert (
            doc["history"][k] == ref["history"][tag] and len(doc["history"][k]) == 524
        )
        for a, b in zip(doc["checks"], ref["checks"], strict=True):
            assert a["step"] == b["step"] and a["scores"][k] == b["scores"][tag]
        data = [r for r in rows if r["key"] == k]
        assert [(r["group"], r["step"]) for r in data] == [
            (i // 4, 44 + 32 * i) for i in range(16)
        ]
        out = {"opt": doc["opt"], "run": name, "arm": k}
        for field in ("wall_ms", "gpu_ms"):
            out.update(distribution([r[field] for r in data], field))
        for i, field in enumerate(("forward_ms", "backward_ms", "optimizer_ms")):
            out.update(distribution([r["phase_ms"][i] for r in data], field))
        for field in ("resident", "peak"):
            out[field + "_MiB"] = doc["setup"][k][field] / 2**20
        mx = paired(rows, "mx", k)
        nv = paired(rows, "nv", k)
        out.update(
            vs_mx=mx["speed"],
            min_vs_mx=min(mx["groups"]),
            passed=sum(x >= 1.3 for x in mx["groups"]),
            vs_nv=nv["speed"],
            gains=sum(x > 1 for x in nv["groups"]),
            **{f"group_{j}": value for j, value in enumerate(mx["groups"])},
        )
        yield out


def report(folder, out):
    rows = [
        r
        for i in (0, 1)
        for name in ("densefuse", "denserepeat")
        for r in timing(folder, i, name)
    ]
    out.mkdir(exist_ok=True, parents=True)
    write(out / "updates.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ROOT)
    p.add_argument("--out", type=Path, default=ROOT)
    a = p.parse_args()
    report(a.folder, a.out)
