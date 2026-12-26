"""Validate each E128 precision pair before aggregating token and GPU-time readouts."""

import argparse
from pathlib import Path
from statistics import mean

from . import report_situ_h128_learning as learning
from .report_nvfp4_tail import write
from .report_situ_h128_pool import CORPUS, crossing, stream_hash, sustained
from .train_situ_panels import EARLIER, REFERENCE, STUDY, frozen, load, signature


def checked(path, opt, seed, arm):
    prior = load(EARLIER / opt / f"bf16_fp32_{seed}.json")
    record = load(path)
    assert record["reference"] == signature(REFERENCE)
    for field in (
        "device",
        "torch",
        "data",
        "init",
        "tokens",
        "params",
        "validation",
        "zero",
    ):
        assert record[field] == prior[field], field
    ref = load(REFERENCE) if opt == "muon" else prior
    learning.audit(record, 128, opt, seed, arm, study=STUDY, pool=ref)
    for key, n in [
        ("data", learning.END),
        ("validation", 0),
        ("consumed", record["step"]),
    ]:
        assert stream_hash(CORPUS, seed, n) == record[key], key
    return record


def late_pairs(rows):
    """Separate the late fixed-token gap from changes at readout and extra steps."""
    for basis in ("data", "time"):
        late = [
            p for p in rows if p["basis"] == basis and p["mx_step"] in learning.LATE
        ]
        assert tuple(p["mx_step"] for p in late) == learning.LATE
        assert len({(p["seed"], p["opt"]) for p in late}) == 1
        result = {k: late[0][k] for k in ("opt", "seed")}
        result.update(
            basis=basis,
            nv_last_step=late[-1]["nv_step"],
            max_budget_error_pct=(
                100 * max(abs(p["nv_ms"] / p["mx_ms"] - 1) for p in late)
                if basis == "time"
                else ""
            ),
        )
        for view in ("native", "bf16"):
            result[f"{view}_joint_wins"] = sum(
                p[f"{view}_loss_nv"] < p[f"{view}_loss_mx"]
                and p[f"{view}_accuracy_nv"] > p[f"{view}_accuracy_mx"]
                for p in late
            )
            for metric in ("loss", "accuracy"):
                key = f"{view}_{metric}"
                result[key] = mean(p[f"{key}_nv"] - p[f"{key}_mx"] for p in late)
        # The common model also recomputes dispatch with FP32 routing.
        # This difference cannot isolate quantization of any one layer.
        for metric in ("loss", "accuracy"):
            result[f"readout_{metric}"] = (
                result[f"native_{metric}"] - result[f"bf16_{metric}"]
            )
        yield result


def verify_muon_replay(root):
    """Check the frozen experiment, the isolated changes and the corrected replay."""
    old = load(EARLIER / "muon/bf16_fp32_713.json")
    new = load(root / "muon/publish713.json")
    drift = load(root / "drift.json")
    assert set(drift) == {"gwp", "gpw", "spp", "gpp"}
    for label, record in drift.items():
        expected = old if label == "spp" else new
        assert record["history"] == expected["history"][:600]
    assert old["history"][:525] == new["history"][:525]
    assert old["history"][525] != new["history"][525]
    signal = load(root / "rounding.json")
    assert (signal["step"], signal["seed"], signal["prefix"]) == (525, 713, 526)
    changed = [g for g in signal["groups"] if any(map(any, g["differences"]))]
    assert len(changed) == 1
    group = changed[0]
    assert group["shape"] == [768, 512] and group["first"]["stage"] == "norm"
    assert group["first"]["count"] == 1
    assert group["differences"][0] == [30434, 360952, 0]
    replay = load(root / "independent713.json")
    learning.audit(
        replay,
        128,
        "muon",
        713,
        "publish",
        study=STUDY,
        pool=load(REFERENCE),
        time_control=True,
    )
    assert replay["independent_norms"] and replay["reference"] == signature(REFERENCE)
    for k in ("validation", "data", "init", "zero", "device", "torch"):
        assert replay[k] == old[k] == new[k]
    assert replay["history"] == old["history"][: learning.END]
    for a, b in zip(replay["fixed"], old["fixed"], strict=True):
        for k in ("step", "native", "bf16"):
            assert a[k] == b[k]


def report(root, partial=False):
    tables = {
        name: []
        for name in (
            "performance",
            "points",
            "late_pairs",
            "sustained",
            "crossings",
            "summary",
            "sensitivity",
        )
    }
    for opt in ("muon", "adamw"):
        folder = root / opt
        controls = []
        points = []
        for seed in learning.SEEDS:
            files = [folder / f"{arm}{seed}.json" for arm in ("mx", "publish")]
            if partial and not files[0].exists():
                assert not files[1].exists()
                continue
            mx = checked(files[0], opt, seed, "mx")
            controls.append(mx)
            tables["performance"].append(learning.performance(mx))
            if partial and not files[1].exists():
                continue
            nv = checked(files[1], opt, seed, "publish")
            learning.match(mx, nv)
            tables["performance"].append(learning.performance(nv))
            rows = list(learning.points(mx, nv))
            points.extend(rows)
            tables["points"].extend(rows)
            tables["late_pairs"].extend(late_pairs(rows))
            timing = sustained(mx, nv)
            prior = load(EARLIER / opt / f"bf16_fp32_{seed}.json")
            timing["prior_nv_history_equal"] = (
                prior["history"][: learning.END] == nv["history"][: learning.END]
            )
            tables["sustained"].append(timing)
            for view in ("native", "bf16"):
                tables["crossings"].append(crossing(rows, view))
            print(
                opt, seed, round(timing["speed"], 4), timing["prior_nv_history_equal"]
            )
        if len(controls) == len(learning.SEEDS):
            margins = frozen(controls)
            assert load(folder / "margins.json") == margins
            if len({row["seed"] for row in points}) == len(learning.SEEDS):
                tables["summary"].extend(learning.comparisons(points, margins))
                tables["sensitivity"].extend(learning.sensitivity(points))
    for name, rows in tables.items():
        if rows:
            write(root / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=STUDY)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--check-replay", action="store_true")
    args = p.parse_args()
    report(args.root, args.partial)
    if args.check_replay:
        verify_muon_replay(args.root)
