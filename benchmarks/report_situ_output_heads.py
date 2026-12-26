"""Audit E128 per-head O comparisons and report same-seed interactions."""

import argparse
from collections import defaultdict
from math import inf, sqrt
from pathlib import Path
from statistics import mean, stdev

from benchmarks.archive_sources import same_sources

from . import report_situ_finish as prior
from . import train_situ_output_heads as job
from .report_nvfp4_tail import write
from .report_situ_panels import late_pairs

metric = prior.metric
load = metric.load
KEYS = ("mx", "nv")


# SHA-256 of the consumed training windows, checked against the local
# TinyStories corpus. A checkout without that corpus can replay these rows.
_STREAMS = {
    (713, 3904): "8a5b4b0c951994da4fe4e540f9f2869e3dbd9e6f113059570bf556c0d653037a",
    (711, 3899): "aa3ce93a42f4b1c8a57a67ecc042470593cf58fd97c131bf97227427c4678ebc",
    (713, 3000): "5082fb8d2c2f6ca1f32e292fa8d96744c445da4666bf87be2b5ea766d91dca6d",
    (712, 3872): "dcb0000b9e9a33aac4060e2a4df1ddd111daabce4114ae88dfb513d9be1af391",
    (712, 3000): "a51badf0620c9560dc2c4984f6398d0029a5125f7b25fd5e01ec7251197d007e",
    (711, 3000): "a7e490fdad97cf68159a6fd7c0052ff5386bb1fe772d545d1db8931627450703",
    (712, 3884): "7521cfa7274d8ed87e97f456947f254822ef78727b139196981df16cb8656ac6",
}


def audit(d, ref, key, split):
    seed = ref["seed"]
    assert (
        same_sources(
            d["source"],
            job.stamp(),
            "78feebc6074c6e28aaf067b3a07cd6787a1fb28ddfe3a1dee89ec3044a7496ed",
        )
        and d["split"] is split
    )
    assert d["base"] == job.control.signature(job.data.reference("muon", key, seed))
    assert d["protocol"] == job.control.signature(job.ROOT / "protocol.md")
    for k in (
        "opt",
        "seed",
        "experts",
        "arm",
        "init",
        "params",
        "data",
        "validation",
        "tokens",
        "zero",
        "torch",
        "ids_bytes",
        "eval_model_bytes",
    ):
        assert d[k] == ref[k], k
    assert (d["device"] == ref["device"]) == (seed != 712)
    assert len(d["rng3000"]) == 64
    assert all(
        d["counts"].get(k, 0) == (4 if key == "nv" else 0) for k in job.inline.ROLES
    )
    assert d["counts"].get("bytes", 0) == (job.inline.REMOVED if key == "nv" else 0)
    assert d["peak_bytes"] >= d["resident_bytes"] > 0 and 0 < d["setup_s"] < inf
    expected = (
        prior.stream_hash(prior.CORPUS, seed, d["step"])
        if prior.CORPUS.is_file()
        else _STREAMS[seed, d["step"]]
    )
    assert d["consumed"] == expected
    assert 3000 <= d["step"] <= 4500 and d["step"] == len(d["history"])
    prior.history(d["history"])
    job.check_history(d["history"], ref, split)
    t = {100: 0.0}
    cursor = 100
    for step, ms in d["intervals"]:
        assert step > cursor and 0 < ms < inf
        t[step] = t[cursor] + ms
        cursor = step
    assert cursor == d["step"]
    assert [r["step"] for r in d["fixed"]] == list(range(100, 3001, 100))
    for row in d["fixed"] + d["budget"]:
        assert row["ms"] == t[row["step"]]
        assert metric.valid(row["native"]) and metric.valid(row["bf16"])
    for row, orig in zip(d["fixed"], ref["fixed"], strict=True):
        assert row["refstep"] == row["step"]
        if not split:
            assert all(row[k] == orig[k] for k in ("step", "native", "bf16"))
    if key == "mx":
        assert not d["budget"] and cursor == 3000
    else:
        assert tuple(r["refstep"] for r in d["budget"]) == metric.LATE
        assert cursor == d["budget"][-1]["step"]


def pair(folder, seed, split, base):
    docs = {}
    for key in KEYS:
        d = load(job.path(folder, seed, split, key))
        audit(d, base[key], key, split)
        docs[key] = d
    metric.match(docs["mx"], docs["nv"])
    return docs


def effects(whole, heads):
    for window, steps in (
        ("first", (100,)),
        ("600", (600,)),
        ("late", metric.LATE),
        ("end", (3000,)),
    ):
        for view in ("native", "bf16"):
            for j, label in enumerate(("loss", "accuracy_pp")):
                vals = {}
                for name, p in (("whole", whole), ("heads", heads)):
                    for key in KEYS:
                        vals[name + "_" + key] = mean(
                            p[key]["fixed"][t // 100 - 1][view][j] for t in steps
                        ) * (100 if j else 1)
                    vals[name + "_gap"] = vals[name + "_nv"] - vals[name + "_mx"]
                yield {
                    "seed": whole["mx"]["seed"],
                    "window": window,
                    "view": view,
                    "metric": label,
                    **vals,
                    "nv_effect": vals["heads_nv"] - vals["whole_nv"],
                    "mx_effect": vals["heads_mx"] - vals["whole_mx"],
                    "interaction": vals["heads_gap"] - vals["whole_gap"],
                }


def aggregate(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["window"], row["view"], row["metric"]].append(row)
    for (window, view, label), group in buckets.items():
        assert tuple(r["seed"] for r in group) == metric.SEEDS
        out = {"window": window, "view": view, "metric": label}
        for k in ("whole_gap", "heads_gap", "nv_effect", "mx_effect", "interaction"):
            values = [r[k] for r in group]
            m = mean(values)
            width = 4.302653 * stdev(values) / sqrt(3)
            out.update(
                {
                    k: m,
                    k + "_low": m - width,
                    k + "_high": m + width,
                    k + "_wins": sum(
                        v < 0 if label == "loss" else v > 0 for v in values
                    ),
                }
            )
        yield out


def report(folder):
    tables = defaultdict(list)
    curves = defaultdict(list)
    bases = []
    for seed in metric.SEEDS:
        mx, nv, *_ = prior.controls("muon", seed)
        bases.append(mx)
        base = {"mx": mx, "nv": nv}
        whole = pair(folder, seed, False, base) if seed == 712 else base
        heads = pair(folder, seed, True, base)
        for key in KEYS:
            assert whole[key]["device"] == heads[key]["device"]
            if seed == 712:
                assert whole[key]["rng3000"] == heads[key]["rng3000"]
        tables["effects"].extend(effects(whole, heads))
        for label, p in (("whole", whole), ("heads", heads)):
            samples = list(metric.points(p["mx"], p["nv"]))
            curves[label].extend(samples)
            for table, rows in (("points", samples), ("late", late_pairs(samples))):
                tables[table].extend({"boundary": label, **r} for r in rows)
            ratio = p["mx"]["fixed"][-1]["ms"] / p["nv"]["fixed"][-1]["ms"]
            for key in KEYS:
                tables["performance"].append(
                    {
                        "boundary": label,
                        "precision": key,
                        "speedup": ratio,
                        **metric.performance(p[key]),
                    }
                )
    tables["interaction"].extend(aggregate(tables["effects"]))
    margins = load(job.control.ROOT / "muon" / "margins.json")
    assert job.control.frozen(bases) == margins
    for label, rows in curves.items():
        tables["summary"].extend(
            {"boundary": label, **r} for r in metric.comparisons(rows, margins)
        )
    for name, rows in tables.items():
        write(folder / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=job.ROOT)
    report(parser.parse_args().folder)
