"""Audit 4K D512 pack screens, phase timing groups, and registered schedules."""

import csv
import json
from hashlib import sha256
from math import isfinite
from statistics import median

from rtx.configs.projection_pipeline import FRONT_PACK, WARP_OUT

from .report_projection_registers import audit, write
from .report_projection_slots import ROOT as SLOTS
from .report_projection_slots import name

ROOT = SLOTS.parent / "turns"


def screen_rows(path, paired, label, gpu):
    data = json.loads(path.read_bytes())
    assert paired["screen"] == sha256(path.read_bytes()).hexdigest()
    assert data["device"] == paired["uuid"]
    for attr in ("torch", "cutlass", "reverse", "source"):
        assert data[attr] == paired[attr]
    assert data["seconds"] >= data["setup"] > 0 and data["peak"] > 0
    base, size = {
        "turns": ([12, 9216, 0, 2], 37),
        "residency": ([12, 9216, 0, 2, 2, 2], 49),
        "panels": ([4, 2, 2, 2, 2, 8, 0], 32),
        "burst": ([0, 1, 16, 2], 32),
        "reciprocal": ([4, 7168, 16, 0], 36),
        "launch": ([1, 1, -1, -1], 36),
        "xfirst": ([4, 7168, 0], 29),
        "commit": ([0, 0, 2, 2, 2], 32),
        "vectors": ([0, 0, 2, 2, 2], 25),
        "half": ([128, 2, 2, 2], 13),
        "split": ([4, 7168, 0], 23),
        "fold": ([4, 7168, 0], 28),
        "preset": ([4, 7168, 0], 20),
        "wide": ([128, 2, 2, 8, 1], 17),
    }[label]
    assert paired["base"] == base
    assert set(paired["choice"]) == {"1", "8"}
    fields = data["us"]
    assert set(fields) == {"1_0", "1_1", "8_0", "8_1"}
    for key, samples in fields.items():
        assert len(samples) == size
        assert samples.keys() == fields["1_1"].keys() and name(base) in samples
        depth, train = map(int, key.split("_"))
        assert all(
            len(rows) == 16
            and all(
                len(r) == train + 1 and all(isfinite(x) and x > 0 for x in r)
                for r in rows
            )
            for rows in samples.values()
        )
        order = sorted(samples, key=lambda k, s=samples: median(t[0] for t in s[k]))
        if train:
            assert order[0] == name(paired["choice"][str(depth)])
        for rank, k in enumerate(order, 1):
            yield {
                "gpu": gpu,
                "study": label,
                "calls": depth,
                "train": train,
                "rank": rank,
                "config": k,
                "control": int(k == name(base)),
                "fwd_us": median(t[0] for t in samples[k]),
                "bwd_us": median(t[1] for t in samples[k]) if train else "",
            }


def paired_rows(root, gpu, pair, choice):
    """Audit a search and an independent confirmation of one schedule."""
    fixed = json.loads((root / f"fixed{gpu}.json").read_bytes())
    for k in ("uuid", "torch", "screen", "base", "reverse"):
        assert pair[k] == fixed[k]
    assert fixed["choice"] == choice
    assert set(fixed["results"]) == {"1", "8"}
    assert fixed["grad"] == {
        "dx": "coop_3",
        "dw": "64x64",
        "parallel": "dw_first",
        "prepack": False,
    }
    for label, doc in (("search", pair), ("fixed", fixed)):
        for n, data in doc["results"].items():
            assert set(data) == (
                {"mx", "serial", "mx_control"}
                if label == "search"
                else {"mx", "serial"}
            )
            winner = doc["choice"][n] if label == "search" else doc["choice"]
            for k, r in data.items():
                assert r["replays_per_sample"] == 12
                row = {
                    "gpu": gpu,
                    "calls": int(n),
                    "study": label,
                    "comparison": k,
                    "base": "front" if k == "serial" else "mx",
                    "candidate": name(pair["base"] if k == "mx_control" else winner),
                    "fwd_wins": sum(t[0] > 1 for t in r["ratios"]),
                }
                yield audit(row, r, bool(gpu))


def trace_rows(root, gpu, fixed):
    meta = json.loads((root / f"training{gpu}.json").read_bytes())
    assert meta["device"] == fixed["uuid"] and meta["torch"] == fixed["torch"]
    with (root / f"training{gpu}.csv").open() as f:
        data = list(csv.DictReader(f))
    assert meta["count"] == 32 and len(data) == 192
    assert {tuple(v) for v in meta["order"]} == {
        (arm, n) for arm in ("mx", "serial", "early") for n in (1, 8)
    }
    for j, ((arm, n), times) in enumerate(zip(meta["order"], meta["ns"], strict=True)):
        group = data[j * 32 : (j + 1) * 32]
        for idx, (r, pair) in enumerate(zip(group, times, strict=True)):
            assert r["arm"] == arm and int(r["calls"]) == n and int(r["replay"]) == idx
            assert [float(r[k + "_event_ns"]) for k in ("f", "b")] == pair
            assert int(r["first_span_ns"]) == int(r["pack_ns"]) + int(
                r["gemm_ns"]
            ) - int(r["overlap_ns"])
            if arm != "mx":
                assert (int(r["pack_blocks"]), int(r["pack_threads"])) == (
                    (1792, 128) if arm == "early" else (768, 384)
                )
        # The first replay starts at a synchronized arm boundary.
        yield {
            "gpu": gpu,
            "arm": {"mx": "mx", "serial": "warp", "early": "front"}[arm],
            "calls": n,
            **{
                k: median(float(r[k]) for r in group[1:])
                for k in group[0]
                if k.endswith("_ns")
            },
            "outside_f_ns": median(
                float(r["f_event_ns"]) - int(r["f_graph_ns"]) for r in group[1:]
            ),
        }


def rebuild(root=ROOT, output=ROOT):
    cards = set()
    screens = []
    pairs = []
    nodes = []
    for gpu in (0, 1):
        fixed = json.loads((root / f"fixed{gpu}.json").read_bytes())
        assert fixed["base"] == WARP_OUT.key and fixed["tested"] == FRONT_PACK.key
        assert fixed["grad"] == {
            "dx": "coop_3",
            "dw": "64x64",
            "parallel": "dw_first",
            "prepack": False,
        }
        cards.add(fixed["uuid"])
        nodes.extend(trace_rows(root, gpu, fixed))
        search = fixed["search"]
        assert search["rows"] == 4096 and search["hot_ms"] > 0
        successes = {
            r["fwd"] for r in search["trials"] if r["us"] is not None and r["us"] > 0
        }
        assert {WARP_OUT.key, FRONT_PACK.key, search["winner"]} <= successes
        for label in ("turns", "residency", "fixed"):
            record = fixed
            if label != "fixed":
                record = json.loads((root / f"{label}pair{gpu}.json").read_bytes())
                screens.extend(
                    screen_rows(root / f"{label}screen{gpu}.json", record, label, gpu)
                )
            assert record["reverse"] == bool(gpu)
            assert all(record[k] == fixed[k] for k in ("uuid", "torch", "cutlass"))
            assert set(record["results"]) == {"1", "8"}
            for n in (1, 8):
                comparisons = record["results"][str(n)]
                assert set(comparisons) == {"mx", "serial", "mx_control"}
                for key in ("mx", "serial", "mx_control"):
                    r = comparisons[key]
                    assert r["replays_per_sample"] == 12
                    info = {
                        "gpu": gpu,
                        "study": label,
                        "calls": n,
                        "base": "warp" if key == "serial" else "mx",
                        "candidate": "warp"
                        if key == "mx_control"
                        else "front"
                        if label == "fixed"
                        else "selected",
                    }
                    row = audit(info, r, record["reverse"])
                    row["fwd_wins"] = sum(v[0] > 1 for v in r["ratios"])
                    pairs.append(row)
    assert len(cards) == 2
    write(output / "screens.csv", screens)
    write(output / "paired.csv", pairs)
    write(output / "nodes.csv", nodes)


if __name__ == "__main__":
    rebuild()
