"""Audit E32 backward qualification and measure concurrency from actual intervals."""

import argparse
import math
from pathlib import Path
from statistics import geometric_mean, median

from benchmarks.archive_sources import same_sources

from . import compare_situ_e32_tail as task
from . import compare_situ_e32_tail_order as swapped
from . import compare_situ_e32_tail_pack as writers
from . import compare_situ_e32_tail_rotate as rotated
from . import probe_situ_e32_tail_clip as probe
from . import report_situ_e32 as old
from . import report_situ_e32_pack as packed
from .report_nvfp4_tail import write


def timing(d, idx, card, trial):
    assert d["tail_sources"] == task.sources()
    assert d["tail_plan"] == task.PLANS[idx]
    reverse = bool(card) ^ (trial == "mirror")
    if trial == "mirror":
        assert d["driver"] == task.signature(Path(swapped.__file__))
    arms = task.trial.ARMS
    assert list(d["setup_s"]) == list(arms[::-1] if reverse else arms)
    # These initial FP32 screens consume RNG in build order. The driver
    # reseeds each arm for the exact gradient and update comparisons.
    assert d["checks"]["current"][0] == d["checks"]["candidate"][0]
    for r in old.check(d, idx, card):
        yield {"run": trial, **r}


def spans(names, window, paired):
    assert len(window) == 18

    def one(fragment):
        (event,) = [v for v in window if fragment in names[v[0]]]
        return event

    def overlap(a, b):
        return max(0, min(a[3], b[3]) - max(a[2], b[2]))

    assert all(0 <= j < len(names) and 0 <= t < u < math.inf for j, _, t, u in window)
    dx = one("o1024256")
    gate = one("o2561024")
    combine = one("TokenReduce")
    assert dx[1] == combine[1] and (dx[1] != gate[1]) == paired
    assert dx[3] <= combine[2]
    return {
        "backward": max(r[3] for r in window) - min(r[2] for r in window),
        "gate_span": max(gate[3], combine[3]) - min(dx[2], gate[2]),
        "dx": dx[3] - dx[2],
        "combine": combine[3] - combine[2],
        "gate_dw": gate[3] - gate[2],
        "overlap_dx": overlap(dx, gate),
        "overlap_combine": overlap(combine, gate),
    }


def traces(doc, card, uuid):
    assert doc["device"] == uuid and same_sources(
        doc["sources"],
        task.trial.sources(0),
        "60ebe293550ef38d8f71fd69f09994d7e78f5d5e6b80692a787e14b0ea8c3d04",
    )
    assert doc["tail_sources"] == task.sources()
    assert set(doc["arms"]) == {"current", task.PLANS[0]}
    for name in ("current", task.PLANS[0]):
        a = doc["arms"][name]
        assert len(a["windows"]) == 26
        rows = [spans(a["names"], w, name != "current") for w in a["windows"]]
        yield {
            "device": card,
            "schedule": name,
            **{k: median(r[k] for r in rows) for k in rows[0]},
        }


def screens(root, card, uuid, version):
    for name, idx, count in (
        ("split", 5 * card, 10),
        ("join2", 5 * card, 15),
        ("cross", 0, 17),
        ("small", 5, 17),
    ):
        d = old.load(root, f"{name}{card}")
        assert d["case"] == idx and d["shape"] == list(old.CASES[idx])
        assert (
            d["reverse"] == bool(card) and d["uuid"] == uuid and d["torch"] == version
        )
        assert (
            len(d["ms"]) == count
            and d["ms"].keys() == d["checks"].keys() == d["setup"].keys()
        )
        if name in ("cross", "small"):
            assert task.PLANS[idx] in d["ms"]
        for k, vals in d["ms"].items():
            assert len(d["checks"][k]) == 5 and d["setup"][k] > 0
            assert all(0.85 < c <= 1.0001 and 0 <= e < 0.6 for c, e in d["checks"][k])
            assert len(vals) == 12 and all(
                len(r) == 4 and all(0 < v < math.inf for v in r) for r in vals
            )
            yield {
                "screen": name,
                "tokens": old.CASES[idx][1] * 8,
                "device": card,
                "schedule": k,
                **{
                    p + "_us": 1000 * median(r[i] for r in vals)
                    for i, p in enumerate(("forward", "backward", "adamw", "total"))
                },
            }


def clipping(root, card, uuid):
    for swap in (False, True):
        d = old.load(root, f"{'revclip' if swap else 'clip'}{card}")
        assert (
            same_sources(
                d["sources"],
                task.trial.sources(0),
                "60ebe293550ef38d8f71fd69f09994d7e78f5d5e6b80692a787e14b0ea8c3d04",
            )
            and d["tail_sources"] == task.sources()
        )
        assert d["driver"] == task.signature(Path(probe.__file__))
        assert d["profile"] == task.signature(Path(probe.profiler.__file__))
        assert d["device"] == uuid and d["reverse"] == bool(card ^ swap)
        assert set(d["rows"]) == {
            *probe.KEYS,
            *(a + "/" + b for a in probe.KEYS for b in probe.KEYS),
        }
        for k, rows in d["rows"].items():
            assert len(rows) == 24 and all(
                len(r["samples"]) == 26
                and r["us"] == median(r["samples"])
                and min(r["samples"]) > 0
                for r in rows
            )
            (norm,) = [r for r in rows if "LpNormFunctor" in r["kernel"]]
            yield {
                "device": card,
                "built_first": "candidate" if d["reverse"] else "current",
                "source": k,
                "norm_us": norm["us"],
                "update_us": sum(r["us"] for r in rows if "ReadPending" in r["kernel"]),
                "publish_us": sum(r["us"] for r in rows if "Finish" in r["kernel"]),
                "sum_us": sum(r["us"] for r in rows),
            }


def packing(root, card, uuid):
    for prefix, shift in (("pack", 0), ("r1_", 1), ("r2_", 2), ("swap", 0)):
        swap = prefix == "swap"
        for idx in (5, 0):
            d = old.load(root, f"{prefix}{idx}gpu{card}")
            assert d["device"] == uuid and d["mirror"] == swap
            assert d["driver"] == task.signature(Path(writers.__file__))
            assert (
                d["tail_sources"] == task.sources()
                and d["tail_plan"] == task.PLANS[idx]
            )
            if shift:
                assert d["rotation"] == shift and d[
                    "rotation_driver"
                ] == task.signature(Path(rotated.__file__))
            keys = writers.pack.KEYS
            keys = keys[shift:] + keys[:shift]
            assert list(d["setup"]) == [
                "separate",
                *(keys[::-1] if card ^ swap else keys),
            ]
            for r in packed.audit(d, idx, card):
                yield {
                    "mirror": swap,
                    "order": "/".join(list(d["setup"])[1:]),
                    "control_slot": list(d["setup"]).index(r["control"]),
                    "writer_slot": list(d["setup"]).index(r["writer"]),
                    **r,
                }


def balanced(weights):
    # Each writer takes each construction position once on each card.
    groups = {}
    keys = ("device", "tokens", "control", "writer", "phase")
    for row in weights:
        if not row["mirror"]:
            groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    for key, rows in groups.items():
        for role in ("control", "writer"):
            assert sorted(r[role + "_slot"] for r in rows) == [1, 2, 3]
        ratios = [r[f"group{i}"] for r in rows for i in range(1, 5)]
        yield {
            **dict(zip(keys, key, strict=True)),
            "gain": geometric_mean(r["paired"] for r in rows),
            "groups_faster": sum(v > 1 for v in ratios),
            "weakest": min(ratios),
            **{f"writer_slot{r['writer_slot']}": r["paired"] for r in rows},
        }


def report(root):
    timings, windows, trials = [], [], []
    clips, weights = [], []
    devices = set()
    for card in (0, 1):
        ref = old.load(root, f"pair{card}")
        uuid = ref["device"]
        devices.add(uuid)
        for name, idx in (("pair", 0), ("repeat", 0), ("floor", 5), ("mirror", 0)):
            d = old.load(root, f"{name}{card}")
            assert d["device"] == uuid and d["torch"] == ref["torch"]
            if name == "repeat":
                assert d["checks"] == ref["checks"]
            if name == "mirror":
                for k, other in zip(
                    task.trial.ARMS, reversed(task.trial.ARMS), strict=True
                ):
                    assert d["checks"][k] == ref["checks"][other]
            timings.extend(timing(d, idx, card, name))
        windows.extend(traces(old.load(root, f"trace{card}"), card, uuid))
        trials.extend(screens(root, card, uuid, ref["torch"]))
        clips.extend(clipping(root, card, uuid))
        weights.extend(packing(root, card, uuid))
    assert len(devices) == 2
    write(root / "timing.csv", timings)
    write(root / "overlap.csv", windows)
    write(root / "screens.csv", trials)
    write(root / "clipping.csv", clips)
    write(root / "packing.csv", weights)
    write(root / "balanced.csv", list(balanced(weights)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=task.ROOT)
    report(p.parse_args().root)
