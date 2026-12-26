"""Check compiler cache transitions and the complete D512 training trajectory."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from struct import pack

from .report_encoder_deployment import OPTS, ROOT, read, verify, write


def verify_stage(d, rec, kind, stage):
    live = d["live"][kind]
    assert rec["stage"] == stage and rec["kind"] == kind
    for key in ("device", "opt", "torch", "width"):
        assert rec[key] == live[key]
    assert rec["pid"] != live["pid"] and rec["score"] == live["score"]
    data = b"".join(pack("=3d", *row) for row in live["history"])
    assert sha256(data).hexdigest() == rec["history_digest"]
    if kind == "nv":
        for r, l in zip(rec["bindings"], live["bindings"], strict=True):
            assert r["key"] == l["key"] and r["plan"] == l["plan"] and r["trials"] == 0
    else:
        assert rec["bindings"] == live["bindings"]
    assert 0 < rec["build_and_bind"] < rec["startup"] < float("inf")
    assert 0 < rec["seconds"] < float("inf")
    stats = rec["stats"]
    hits = stats["inductor"].get("fxgraph_cache_hit", 0)
    misses = stats["inductor"].get("fxgraph_cache_miss", 0)
    aot = stats["aot_autograd"].get("autograd_cache_hit", 0)
    assert stats["aot_autograd"].get("autograd_cache_bypass", 0) == 1 and aot == 0
    assert (hits, misses) == ((0, 2) if stage == "fill" else (2, 0))
    if rec["counts"] != live["counts"]:
        assert (hits or aot) and not rec["counts"]
    return {
        "optimizer": live["opt"],
        "precision": kind,
        "stage": stage,
        "fx_hits": hits,
        "fx_misses": misses,
        "aot_hits": aot,
        "startup": rec["startup"],
        "updates": rec["seconds"],
        "total": rec["startup"] + rec["seconds"],
    }


def report(folder=ROOT, inputs=None):
    rows = []
    for board, opt in enumerate(OPTS):
        d = read(folder / f"d512-{opt}.json")
        verify(d, 512, opt)
        path = folder / f"compiler-{opt}.json"
        logs = {} if inputs else read(path)
        for stage in ("fill", "reload"):
            local = {}
            for kind in ("mx", "nv"):
                key = f"{kind}.fx-{stage}"
                if inputs:
                    logs[key] = read(inputs / f"512-{board}" / f"{key}.json")
                item = verify_stage(d, logs[key], kind, stage)
                rows.append(item)
                local[kind] = item
            print(opt, stage, round(local["mx"]["total"] / local["nv"]["total"], 4))
        assert len({r["pid"] for r in logs.values()}) == 4
        assert len({r["source"] for r in logs.values()}) == 1
        if inputs:
            path.write_text(
                json.dumps(logs, allow_nan=False, separators=(",", ":")) + "\n"
            )
    write(folder / "compiler.csv", rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--inputs", type=Path)
    a = p.parse_args()
    report(a.folder, a.inputs)
