"""Paired exact versus shape-adjusted expert Muon on the fixed TinyStories pools."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from benchmarks.archive_sources import same_sources

from . import report_situ_bound_directions as cross
from . import train_situ_muon_exact as study
from .report_nvfp4_tail import write

load, ROOT = cross.load, study.ROOT


def setup(meta, prior, ref, tokens):
    assert meta["tokens"] == tokens
    for field in ("device", "torch", "tokens"):
        assert meta[field] == prior[field]
    assert same_sources(
        meta["sources"],
        study.sources(5 if tokens == 4096 else 0),
        "10bc300afb5b6bc9c6c18d93118db55b022fb809541d2da44ff3b4ba4acd1880",
        "3fbad4a5b5665cd52eb267909ec1770c4927d96518ffadca0704199e5961eba7",
    )
    assert meta["plans"] == [v["winner"] for v in prior["setup"]]
    for k in study.MODES:
        b = ref[k]
        assert meta[k] == dict(b, records=b["records"][:1], history=b["history"][:100])


def scores(t, seed, trial, ref, verify_data):
    cross.audit.audit(ref, t, seed, verify_data)
    assert trial["seed"] == seed and trial["hashes"] == ref["hashes"]
    for k, label in zip(study.MODES, ("nv", "mx"), strict=True):
        a, b = trial[k], ref[k]
        cross.check_history(a)
        assert a["init"] == b["init"] and a["parameters"] == b["parameters"]
        assert a["history"][0] == b["history"][0]
        count, lo, hi = trial["probes"][k]
        assert count == len(study.study.STEPS) * 6 * 32 * 3
        assert 6e-5 - 1e-9 < lo <= hi < 6e-5 + 1e-9
        for x, y in zip(a["records"], b["records"], strict=True):
            assert x["rng"] == y["rng"] and x["state"] != y["state"]
        yield from cross.measurements(t, seed, label + "_shape", b)
        yield from cross.measurements(t, seed, label + "_exact", a)


def effects(rows):
    points = {
        (r["tokens"], r["seed"], r["view"], r["step"], r["path"]): r for r in rows
    }
    assert len(points) == len(rows) == 480
    for t in cross.audit.POOLS:
        for view in ("native", "common"):
            for metric in ("loss", "accuracy_pct"):
                for start in (1000, 800):
                    by_seed = []
                    for seed in study.adam.SEEDS:

                        def avg(
                            path, t=t, seed=seed, view=view, metric=metric, start=start
                        ):
                            return mean(
                                points[t, seed, view, s, path][metric]
                                for s in range(start, 1001, 100)
                            )

                        nv, mx = avg("nv_shape"), avg("mx_shape")
                        ne, me = avg("nv_exact"), avg("mx_exact")
                        by_seed.append(
                            {
                                "nv_shape": nv,
                                "nv_exact": ne,
                                "nv_change": ne - nv,
                                "mx_shape": mx,
                                "mx_exact": me,
                                "mx_change": me - mx,
                                "shape_gap": nv - mx,
                                "exact_gap": ne - me,
                                "gap_change": (ne - me) - (nv - mx),
                            }
                        )
                    for key in by_seed[0]:
                        values = [v[key] for v in by_seed]
                        sign = 1 if metric == "accuracy_pct" else -1
                        yield {
                            "tokens": t,
                            "view": view,
                            "metric": metric,
                            "start": start,
                            "effect": key,
                            "mean": mean(values),
                            "sd": stdev(values),
                            "favorable": sum(v * sign > 0 for v in values)
                            if key.endswith(("change", "gap"))
                            else "",
                            **{
                                f"seed{s}": v
                                for s, v in zip(study.adam.SEEDS, values, strict=True)
                            },
                        }


def report(root, verify_data=False):
    rows = []
    for t in cross.audit.POOLS:
        src = study.parent.ROOT / str(t)
        path = root / str(t)
        prior = load(src / "setup.json")
        list(cross.parent.validate(load(src / "cold.json"), prior, t))
        setup(load(path / "setup.json"), prior, load(src / "731.json"), t)
        for seed in study.adam.SEEDS:
            name = f"{seed}.json"
            rows.extend(
                scores(t, seed, load(path / name), load(src / name), verify_data)
            )
    summary = list(effects(rows))
    write(root / "scores.csv", rows)
    write(root / "summary.csv", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    for r in report(args.root, args.verify_data):
        if r["view"] == "native" and r["start"] == 800:
            print(
                r["tokens"],
                r["metric"],
                r["effect"],
                round(r["mean"], 6),
                r["favorable"],
            )
