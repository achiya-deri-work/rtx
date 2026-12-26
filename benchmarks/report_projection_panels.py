"""Reconstruct held-out ratios and first-pack to first-backward intervals."""

import argparse
import csv
import json
import sqlite3
from pathlib import Path
from statistics import median

from rtx.configs.projection_pipeline import FRONT_PACK

from .report_e32_stack import distribution
from .report_projection_turns import ROOT as TURNS
from .report_projection_turns import audit, screen_rows, write

ROOT = TURNS.parent / "panels"


def extract(path, meta):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        data = iter(
            db.execute(
                "SELECT graphId,start,end,s.value,d.value,gridX,blockX "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds s ON shortName=s.id "
                "JOIN StringIds d ON demangledName=d.id ORDER BY start"
            ).fetchall()
        )
    for mode, key, _ in meta["rows"]:
        nv = key == "nv"
        joint = mode == "joint"
        for i in range(meta["count"]):
            row = [next(data) for _ in range(11 if nv else 5)]
            offset = 2 if nv and joint else 0
            pack, gemm = row[offset : offset + 2]
            extras = row[:2] if offset else row[2:4] if nv else []
            assert all(
                not t[0]
                and t[3] == "vectorized_elementwise_kernel"
                and "FillFunctor<long>" in t[4]
                and t[5:] == (1, 128)
                for t in extras
            )
            bwd = row[4 if nv else 2 :]
            assert pack[0] == gemm[0] and (pack[0] == bwd[0][0]) == joint
            assert all(r[0] == bwd[0][0] for r in bwd)
            assert ("FrontPack" if nv else "MXFP8DualQuant") in pack[3]
            assert ("WarpProjection" if nv else "MXFP8Gemm") in gemm[3]
            assert ("distribution_elementwise" if nv else "VectorQuad") in bwd[0][3]
            end = max(r[2] for r in bwd)
            yield {
                "mode": mode,
                "arm": key,
                "replay": i,
                "pack_ns": pack[2] - pack[1],
                "gemm_ns": gemm[2] - gemm[1],
                "overlap_ns": pack[2] - gemm[1],
                "forward_ns": gemm[2] - pack[1],
                "gap_ns": bwd[0][1] - gemm[2],
                "backward_ns": end - bwd[0][1],
                "other_kernels": len(extras),
                "fills_before_forward": offset,
                "other_ns": sum(t[2] - t[1] for t in extras),
            }
    assert next(data, None) is None


def cadence(doc, device):
    order = ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]
    assert len(doc["rows"]) == 96 and doc["count"] == 32 and not doc["trace"]
    for mode in ("marked", "split", "joint"):
        rows = [(g, k, t) for g, m, k, t in doc["rows"] if m == mode]
        for g, pattern in enumerate(order):
            assert [k for j, k, _ in rows if j == g] == [
                "nv" if (a == "B") ^ doc["reverse"] else "mx" for a in pattern
            ]
        arm = {"gpu": device, "mode": mode}
        for k in ("mx", "nv"):
            arm.update(distribution([t for _, key, t in rows if key == k], k + "_us"))
        ratios = [
            median(t for j, k, t in rows if j == g and k == "nv")
            / median(t for j, k, t in rows if j == g and k == "mx")
            for g in range(4)
        ]
        arm.update(speed=1 / median(ratios), minimum=1 / max(ratios))
        yield arm


def rebuild(root, out):
    screens, pairs, cadences, spans = [], [], [], []
    devices = set()
    for gpu in (0, 1):

        def load(prefix, gpu=gpu):
            return json.loads((root / f"{prefix}{gpu}.json").read_bytes())

        pair = load("pair")
        assert pair["reverse"] == bool(gpu)
        devices.add(pair["uuid"])
        screens.extend(screen_rows(root / f"screen{gpu}.json", pair, "panels", gpu))
        assert set(pair["results"]) == {"1", "8"}
        for n in (1, 8):
            results = pair["results"][str(n)]
            assert set(results) == {"mx", "serial", "mx_control"}
            for name, r in results.items():
                assert r["replays_per_sample"] == 12
                info = {
                    "gpu": gpu,
                    "calls": n,
                    "base": "front" if name == "serial" else "mx",
                    "candidate": "front" if name == "mx_control" else "selected",
                }
                pairs.append(audit(info, r, bool(gpu)))
        doc, trace = load("cadence"), load("trace")
        assert (
            doc["device"] == pair["uuid"]
            and doc["torch"] == pair["torch"]
            and doc["reverse"] == bool(gpu)
        )
        assert trace["trace"] and doc["growth"] == 0
        assert doc["grad"] == {
            "dx": "coop_3",
            "dw": "64x64",
            "parallel": "dw_first",
            "prepack": False,
        }
        assert doc["plan"] == FRONT_PACK.key
        for k in ("reverse", "device", "torch", "plan", "grad", "source", "count"):
            assert doc[k] == trace[k]
        cadences.extend(cadence(doc, gpu))
        csvpath = root / f"trace{gpu}.csv"
        if csvpath.with_suffix(".sqlite").exists():
            write(csvpath, list(extract(csvpath.with_suffix(".sqlite"), trace)))
        with csvpath.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 6 * 32
        for mode in ("marked", "split", "joint"):
            for key in ("mx", "nv"):
                group = [r for r in rows if r["arm"] == key and r["mode"] == mode]
                assert [int(r["replay"]) for r in group] == list(range(32))
                assert all(
                    int(r["other_kernels"]) == (2 if key == "nv" else 0)
                    and int(r["fills_before_forward"])
                    == (2 if key == "nv" and mode == "joint" else 0)
                    for r in group
                )
                assert all(
                    int(r["pack_ns"]) + int(r["gemm_ns"]) - int(r["overlap_ns"])
                    == int(r["forward_ns"])
                    for r in group
                )
                spans.append(
                    {
                        "gpu": gpu,
                        "mode": mode,
                        "arm": key,
                        **{
                            k: median(int(r[k]) for r in group[1:])
                            for k in group[0]
                            if k.endswith("_ns")
                        },
                    }
                )
    assert len(devices) == 2
    for name, rows in [
        ("screens", screens),
        ("paired", pairs),
        ("cadence", cadences),
        ("spans", spans),
    ]:
        write(out / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    args = p.parse_args()
    rebuild(args.root, args.root)
