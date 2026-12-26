"""Recheck every E128 hybrid run against the inline NVFP4 and MXFP8 controls."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import compare_situ_last_forward as timing
from . import report_situ_h128_learning as metric
from . import report_situ_neighbors as previous
from . import train_situ_last_forward as experiment
from .report_nvfp4_tail import write
from .report_situ_h128_pool import CORPUS, crossing, stream_hash, sustained
from .report_situ_panels import late_pairs
from .train_situ_projection_rng import verify

control = experiment.control
load = metric.load


def omit_seed(pairs):
    for basis in ("data", "time"):
        rows = [r for r in pairs if r["basis"] == basis]
        assert [r["seed"] for r in rows] == list(metric.SEEDS)
        assert len({r["opt"] for r in rows}) == 1
        for seed in metric.SEEDS:
            result = {"opt": rows[0]["opt"], "basis": basis, "omitted": seed}
            for key in ("native_loss", "bf16_loss", "native_accuracy", "bf16_accuracy"):
                result[key] = mean(r[key] for r in rows if r["seed"] != seed)
            yield result


def cross_rows(pair):
    """Exchanged scores are keyed by the evaluation graph, not its weights."""
    for p in pair["cross"]:
        for metric_name, i, scale in (("loss", 0, 1), ("accuracy_pp", 1, 100)):
            aa, bb = (scale * p["native"][k][i] for k in ("inline", "publish"))
            ab, ba = (scale * p["exchanged"][k][i] for k in ("publish", "inline"))
            yield {
                "opt": pair["opt"],
                "seed": pair["seed"],
                "step": p["step"],
                "metric": metric_name,
                "nv_train_nv_eval": aa,
                "nv_train_mixed_eval": ab,
                "mixed_train_nv_eval": ba,
                "mixed_train_mixed_eval": bb,
                "native_change": bb - aa,
                "readout_on_nv": ab - aa,
                "readout_on_mixed": bb - ba,
                "training_with_nv_readout": ba - aa,
                "training_with_mixed_readout": bb - ab,
                "interaction": (bb - ba) - (ab - aa),
            }


def audit(candidate, mx, inline):
    opt, seed = mx["opt"], mx["seed"]
    assert candidate["recipe"] == "last" and candidate["independent_norms"] is True
    assert candidate["reference"] == control.signature(control.REFERENCE)
    assert candidate["study"] == control.signature(experiment.ROOT / "protocol.md")
    counts = candidate["compiled"]
    assert all(counts[k] == v for k, v in experiment.FORWARDS.items())
    for k in control.study._READERS:
        if "situ_" in k:
            assert counts[k] == 4
    assert all(counts[k] == 4 for k in experiment.ROLES)
    assert counts["bytes"] == experiment.REMOVED
    metric.match(mx, candidate)
    assert candidate["history"][0] != inline["history"][0]
    metric.audit(
        candidate,
        128,
        opt,
        seed,
        "publish",
        study=control.ROOT,
        pool=load(control.REFERENCE) if opt == "muon" else mx,
        changed_forward=True,
    )
    for k, n in (("data", 3000), ("validation", 0), ("consumed", candidate["step"])):
        assert candidate[k] == stream_hash(CORPUS, seed, n)
    return candidate


def report(folder, partial=False):
    tables = defaultdict(list)
    for opt in ("muon", "adamw"):
        controls, paired = [], []
        groups = defaultdict(list)
        for seed in metric.SEEDS:
            path = folder / opt / f"last{seed}.json"
            if partial and not path.is_file():
                continue
            mx, nv = (
                previous.checked(control.ROOT / opt / f"{r}{seed}.json", opt, seed, r)
                for r in ("mx", "nv")
            )
            inline = previous.checked(
                experiment.INLINE / opt / f"inline{seed}.json", opt, seed, "nv"
            )
            verify(inline, nv, mx)
            last = audit(load(path), mx, inline)
            if seed == 711:
                for name, base in (("inline", inline), ("mx", mx)):
                    pairfile = folder / f"pair_{name}_{opt}.json"
                    if partial and not pairfile.exists():
                        continue
                    pair = load(pairfile)
                    assert pair["control"] == name and pair["opt"] == opt
                    timing.verify(pair, {name: base, "publish": last})
                    tables["paired"].append(timing.summary(pair))
                    if name == "inline":
                        tables["cross"].extend(cross_rows(pair))
            controls.append(mx)
            late = {}
            for recipe, run in (("mx", mx), ("inline", inline), ("last", last)):
                tables["performance"].append(
                    dict(metric.performance(run), recipe=recipe)
                )
                if recipe == "mx":
                    continue
                speed = sustained(mx, run)
                tables["sustained"].append(dict(speed, recipe=recipe))
                points = list(metric.points(mx, run))
                groups[recipe].extend(points)
                late[recipe] = list(late_pairs(points))
                for name, rows in (
                    ("points", points),
                    ("late", late[recipe]),
                    ("crossings", [crossing(points, v) for v in ("native", "bf16")]),
                ):
                    tables[name].extend(dict(row, recipe=recipe) for row in rows)
                print(
                    opt,
                    seed,
                    recipe,
                    round(speed["speed"], 4),
                    *[round(r["native_loss"], 6) for r in late[recipe]],
                )
            paired.extend(previous.effects(late["inline"], late["last"]))
        tables["effects"].extend(paired)
        if len(controls) == 3:
            margins = control.frozen(controls)
            assert margins == load(control.ROOT / opt / "margins.json")
            tables["change"].extend(previous.combine(paired))
            tables["by_seed"].extend(omit_seed(paired))
            for recipe, points in groups.items():
                for name, rows in (
                    ("summary", metric.comparisons(points, margins)),
                    ("sensitivity", metric.sensitivity(points)),
                ):
                    tables[name].extend(dict(r, recipe=recipe) for r in rows)
    if not partial:
        assert len(tables["performance"]) == 18 and len(tables["points"]) == 420
        assert len(tables["paired"]) == 4
        assert len(tables["cross"]) == 20
    for name, rows in tables.items():
        if rows:
            write(folder / f"{name}.csv", rows)

    if not partial:
        from .plot_situ_neighbors import render

        render(
            folder,
            {
                "title": "Final attention projections and held-out quality",
                "headline": "Does higher precision in the last block help?",
                "description": "The mixed run uses MXFP8 for the last QKV and output projections in forward. Both runs keep NVFP4 backward and all SiTU products in NVFP4. The reference uses MXFP8 throughout those layers.",
                "effect": "Mixed minus NVFP4",
                "control": "NVFP4",
                "candidate": "Mixed final attention",
                "first": "inline",
                "second": "last",
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=experiment.ROOT)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report(args.out, args.partial)
