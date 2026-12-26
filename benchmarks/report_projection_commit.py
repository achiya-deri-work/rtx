"""Audit single-call D512 timing with varying TMA barriers and preceding work."""

import json
from collections import defaultdict
from itertools import pairwise, product
from math import isfinite
from statistics import mean, median

from rtx.configs.projection_pipeline import FRONT_PACK

from .report_e32_stack import quantile
from .report_projection_turns import ROOT as TURNS
from .report_projection_turns import audit, name, screen_rows, write

ROOT = TURNS.parent / "commit"
KEYS = ("mx", "dw_first", "dx_first", "serial")


def code_rows(data):
    plans = list(product((0, 1), (0, 1), (2, 3), (2, 1), (2, 1)))
    assert set(data) == set(map(name, plans))
    for spec in plans:
        late, _, stages, loaders, stripe = spec
        row = data[name(spec)]
        assert (row["wait"], row["expect"], row["arrive_expect"]) == (1, 0, 4)
        assert row["code_bytes"] == row["instructions"] * 16 > 0
        assert len(row["control"]) == 3 and "ACQBULK" in row["control"][1 + late]
        baseline = data[name((late, 0, stages, loaders, stripe))]
        assert baseline["machine_sha256"] == row["machine_sha256"]
        yield {
            "plan": name(spec),
            "threads": 256 + 32 * loaders,
            **{k: v for k, v in row.items() if k not in ("control", "sha256")},
        }


def latency(samples):
    result = {}
    for phase, idx in (("fwd", 1), ("bwd", 2)):
        times = [r[idx] for r in samples]
        result.update(
            {f"{phase}_us_p{q}": quantile(times, q / 100) for q in (50, 95, 99)}
        )
    return result


def histories(gpu, doc):
    assert doc["reverse"] == bool(gpu) and doc["growth"] == 0
    assert doc["nv"] == FRONT_PACK.key and doc["mx"] == 1
    assert doc["grad"] == {
        "dx": "coop_3",
        "dw": "64x64",
        "parallel": "dw_first",
        "prepack": False,
    }
    assert len(doc["rows"]) == 32
    orders = ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]
    mixed = defaultdict(list)
    fixed = {k: [[] for _ in orders] for k in KEYS[1:]}
    for i, row in enumerate(doc["rows"]):
        g, j = divmod(i, 8)
        assert (g, j) == (row["group"], row["slot"])
        seq = row["mixed"]
        assert len(seq) == 112 and set(row["fixed"]) == set(KEYS[1:])
        assert all(
            len(r) == 3 and all(isfinite(x) and x > 0 for x in r[1:])
            for rows in [seq, *row["fixed"].values()]
            for r in rows
        )
        assert [r[0] for r in seq] == [r[0] for r in seq[:16]] * 7
        transitions = {(a[0], b[0]) for a, b in pairwise(seq[15:32])}
        assert transitions == set(product(KEYS, repeat=2))
        for a, b in pairwise(seq[15:]):
            mixed[a[0], b[0]].append(b)
        second = (orders[g][j] == "B") ^ bool(gpu)
        for k, rows in row["fixed"].items():
            assert len(rows) == 12 and all(
                t[0] == (k if second else "mx") for t in rows
            )
            f, b = (mean(r[q] for r in rows) for q in (1, 2))
            fixed[k][g].append(["nv" if second else "mx", f, b, f + b])
    rows = []
    for (prev, k), vals in sorted(mixed.items()):
        assert len(vals) == 192
        rows.append(
            {
                "gpu": gpu,
                "previous": prev,
                "current": k,
                "n": len(vals),
                **latency(vals),
            }
        )
    direct = []
    for k, groups in fixed.items():
        ratios = [
            [
                median(r[j] for r in g if r[0] == "mx")
                / median(r[j] for r in g if r[0] == "nv")
                for j in (1, 2, 3)
            ]
            for g in groups
        ]
        speed = [1 / median(1 / x for x in col) for col in zip(*ratios, strict=True)]
        record = {"groups": groups, "ratios": ratios, "speedup": speed}
        direct.append(audit({"gpu": gpu, "calls": 1, "order": k}, record, bool(gpu)))
    return rows, direct


def rebuild(root=ROOT, out=ROOT):
    code = list(code_rows(json.loads((root / "resources.json").read_bytes())))
    screens, pairs, mixed, fixed = [], [], [], []
    cards = set()
    for gpu in (0, 1):
        pair = json.loads((root / f"pair{gpu}.json").read_bytes())
        cards.add(pair["uuid"])
        assert pair["reverse"] == bool(gpu) and set(pair["results"]) == {"1", "8"}
        for label, prefix in (("commit", ""), ("vectors", "vectors")):
            record = (
                json.loads((root / f"{prefix}pair{gpu}.json").read_bytes())
                if prefix
                else pair
            )
            for attr in ("uuid", "reverse", "cutlass", "torch"):
                assert record[attr] == pair[attr]
            assert set(record["results"]) == {"1", "8"}
            screen = list(
                screen_rows(root / f"{prefix}screen{gpu}.json", record, label, gpu)
            )
            if label == "commit":
                assert {r["config"] for r in screen} == {r["plan"] for r in code}
            screens.extend(screen)
            for n, group in record["results"].items():
                assert set(group) == {"mx", "serial", "mx_control"}
                for k, r in group.items():
                    assert r["replays_per_sample"] == 12
                    row = {
                        "gpu": gpu,
                        "calls": int(n),
                        "comparison": k,
                        "study": label,
                        "base": "front" if k == "serial" else "mx",
                        "candidate": name(
                            record["base"] if k == "mx_control" else record["choice"][n]
                        ),
                    }
                    pairs.append(audit(row, r, bool(gpu)))
        doc = json.loads((root / f"history{gpu}.json").read_bytes())
        assert doc["device"] == pair["uuid"] and doc["torch"] == pair["torch"]
        rows, direct = histories(gpu, doc)
        mixed.extend(rows)
        fixed.extend(direct)
    assert len(cards) == 2
    for stem, data in (
        ("screens", screens),
        ("paired", pairs),
        ("mixed", mixed),
        ("fixed", fixed),
        ("code", code),
    ):
        write(out / f"{stem}.csv", data)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    root = parser.parse_args().root
    rebuild(root, root)
