"""Rebuild E32 paired timings with identical backward schedules."""

import argparse
from pathlib import Path
from statistics import median

from benchmarks.archive_sources import same_sources

from . import compare_situ_bank_pair as pair
from . import compare_situ_e32_pack as task
from . import probe_situ_bank_buffers as probe
from . import probe_situ_clip_order as clip
from .report_nvfp4_tail import write
from .report_situ_adam_pack import pair_rows
from .report_situ_bank_finish import archived
from .report_situ_h128_learning import load


def audit(d, i, card, *, archive_root=None):
    assert d["shape"] == list(task.screen.trace.transfer.CASES[i]) and d["case"] == i
    assert d["torch"] == "2.15.0+cu132" and d["reverse"] == bool(card)
    assert d["plan"] == task.tuned.PLAN
    if archive_root is not None:
        prefix = "e32/pair" if "pair" in d else "e32"
        assert d == archived(archive_root, f"{prefix}/pack{i}gpu{card}.json")
    else:
        assert same_sources(
            d["sources"],
            task.sources(i),
            "41baaee99c64e9b99d03cce84c79d8527be9df62bd33de739ab894ce7a468d5f",
            "c2016a62bb744a47717d5fe7900b433df05ff0a64c11b5cc9b18db06401f75ca",
        )
    assert set(d["checks"]) == set(d["setup"]) == {"separate", *task.KEYS}
    for key, c in d["checks"].items():
        assert d["setup"][key] > 0 and len(c) == 5
        assert all(0.85 < a <= 1.0001 and 0 <= b < 0.6 for a, b in c)
        if key != "fresh":
            assert c == d["checks"]["compact"]
    assert len(d["groups"]) == 4
    for j, g in enumerate(d["groups"]):
        assert [r["key"] for r in g] == list(task.order(j, card))
    for a, b in (("fresh", "compact"), ("fresh", "grouped"), ("compact", "grouped")):
        samples = [
            {key: [r["ms"] for r in g if r["key"] == key] for key in (a, b)}
            for g in d["groups"]
        ]
        for row in pair_rows(card, a, b, samples):
            yield {
                "tokens": d["shape"][1] * 8,
                **row,
                "pooled": row["base_p50_us"] / row["writer_p50_us"],
                "saved_us": row["base_p50_us"] - row["writer_p50_us"],
            }


def common(root, devices, *, archive=False):
    times = []
    kernel = []
    for card in (0, 1):
        if archive:
            d = archived(root, f"e32/common{card}.json")
        else:
            d = load(root / f"common{card}.json")
            assert d["sources"] == task.sources(0)
        assert d["device"] == devices[card]
        assert d["reverse"] == bool(card)
        assert d["driver"] == task.tuned.signature(Path(probe.__file__))
        assert d["profile"] == task.tuned.signature(Path(probe.profiler.__file__))
        times.extend(pair_rows(card, "shared", "grouped", d["groups"]))
        assert set(d["arms"]) == {*task.KEYS, "shared"}
        for k, trace in d["arms"].items():
            assert len(trace["backward"]) == 18
            rows = trace["adamw"]
            assert (
                len(rows)
                == {"fresh": 22, "compact": 24, "grouped": 23, "shared": 24}[k]
            )
            assert all(
                len(r["samples"]) == 26 and r["us"] == median(r["samples"])
                for r in rows
            )

            def total(name, rows=rows):
                return sum(r["us"] for r in rows if name in r["kernel"])

            kernel.append(
                {
                    "device": card,
                    "path": k,
                    "norm_us": total("LpNormFunctor"),
                    "update_us": total("ExpertAdamW") + total("ReadPending"),
                    "publication_us": total("Finish") + total("Publication"),
                }
            )
    write(root / "common.csv", times)
    write(root / "optimizer.csv", kernel)


def clipping(root, devices, *, archive=False):
    records = []
    for card in (0, 1):
        if archive:
            d = archived(root, f"e32/clip{card}.json")
        else:
            d = load(root / f"clip{card}.json")
            assert d["sources"] == task.sources(0)
        assert d["device"] == devices[card]
        assert d["reverse"] == bool(card) and d["driver"] == task.tuned.signature(
            Path(clip.__file__)
        )
        assert d["profile"] == task.tuned.signature(Path(probe.profiler.__file__))
        for k in task.KEYS:
            t = d["traces"][k]
            for v in t.values():
                assert (
                    "LpNormFunctor" in v["kernel"]
                    and len(v["samples"]) == 26
                    and v["us"] == median(v["samples"])
                )
            for row in pair_rows(
                card, "original", "reversed", [g[k] for g in d["groups"]]
            ):
                if row["phase"] in ("adamw", "total"):
                    records.append(
                        {
                            "layout": k,
                            "original_norm_us": t["original"]["us"],
                            "reversed_norm_us": t["reversed"]["us"],
                            **row,
                        }
                    )
    write(root / "clipping.csv", records)


def report(root, *, archive=False):
    records = []
    devices = {}
    paired = None
    for i in (5, 0):
        for card in (0, 1):
            d = load(root / f"pack{i}gpu{card}.json")
            assert devices.setdefault(card, d["device"]) == d["device"]
            if paired is None:
                paired = "pair" in d
            assert paired == ("pair" in d)
            if paired:
                assert d["pair"] == task.tuned.signature(Path(pair.__file__))
            records.extend(audit(d, i, card, archive_root=root if archive else None))
    assert len(set(devices.values())) == 2
    if not paired and (root / "common0.json").exists():
        common(root, devices, archive=archive)
    if not paired and (root / "clip0.json").exists():
        clipping(root, devices, archive=archive)
    write(root / "timing.csv", records)
    for r in records:
        if r["phase"] == "total":
            print(
                r["tokens"],
                r["device"],
                r["control"],
                r["writer"],
                round(r["paired"], 5),
                r["passing"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=task.ROOT)
    p.add_argument(
        "--archive",
        action="store_true",
        help="Verify pinned historical records instead of a current-source rerun",
    )
    args = p.parse_args()
    report(args.root, archive=args.archive)
