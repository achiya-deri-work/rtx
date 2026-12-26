"""Audit construction order, qualification, exploratory screens and GPU spans."""

import argparse
import math
from pathlib import Path
from statistics import geometric_mean, median

from benchmarks.archive_sources import same_sources

from . import compare_situ_floor as trial
from . import probe_situ_floor_dy as probe
from . import report_situ_e32 as old
from .report_nvfp4_tail import write

ROOT = trial.ROOT
signature = trial.prior.signature


def timing(d, idx, card, mirror):
    assert same_sources(
        d["fused_sources"],
        trial.sources(idx),
        "2b44299b6743229ed5a725223bcf5733e716b4e534451a443348f24551d71bb6",
        "388012f9c8d7b0e70c7a7d77db98b953e363528248ad9fd560a164447adf1638",
        "481507b37a65b5b9ece1c45d53ae5ef14e8ec048fd773b8be5f0602cf6791f5d",
        "e1fcd4b390f30a7a75023bba9762baf937048a93ef3727904be31c2b94b7980d",
    )
    assert d["fused_plan"] == trial.PLANS[idx] and d["mirror"] == mirror
    arms = trial.trial.ARMS
    assert list(d["setup_s"]) == list(arms[::-1] if card ^ mirror else arms)
    assert d["checks"]["current"][0] == d["checks"]["candidate"][0]
    for r in old.check(d, idx, card):
        yield {"built_first": next(iter(d["setup_s"])), **r}


def balanced(rows):
    groups = {}
    axes = ("tokens", "device", "control", "phase")
    for row in rows:
        groups.setdefault(tuple(row[k] for k in axes), []).append(row)
    for label, records in groups.items():
        assert len(records) == 2 and {r["built_first"] for r in records} == {
            "candidate",
            "current",
        }
        yield {
            **dict(zip(axes, label, strict=True)),
            "speedup": geometric_mean(r["paired"] for r in records),
            "passing": sum(r["passing"] for r in records),
            "weakest": min(r["weakest"] for r in records),
            "baseline_us": geometric_mean(r["base_p50_us"] for r in records),
            "candidate_us": geometric_mean(r["writer_p50_us"] for r in records),
        }


def intervals(a, w, arm):
    names = a["names"]
    assert all(0 <= k < len(names) and 0 <= t < u < math.inf for k, _, t, u in w)
    span = max(e[3] for e in w) - min(e[2] for e in w)
    if arm == "mx":
        assert len(w) == 9 and sum("PingPongGemm" in names[e[0]] for e in w) == 4
        return {"span": span}

    def one(fragment):
        (v,) = [e for e in w if fragment in names[e[0]]]
        return v

    def elapsed(a, b):
        return max(a[3], b[3]) - min(a[2], b[2])

    fused = arm != "current"
    assert len(w) == 18 - int(fused)
    assert sum("triton_poi_fused_div_mul_select" in names[e[0]] for e in w) == int(
        not fused
    )
    z, *x = [e for e in w if "PartnerTile" in names[e[0]]]
    if fused:
        assert not x
        prep = one("Restore")
    else:
        (prep,) = x
    dy = one("TokenTile")
    scatter = one("ScatterRow")
    finish = one("finish_GradientPeaks")
    deriv = one("CorrectedDerivative")
    down, dx, dw = [e for e in w if "PingPongGemm" in names[e[0]]]
    end = one("TokenReduce")
    assert dy[1] != scatter[1] and dx[1] != dw[1] and end[1] == dx[1]
    assert finish[3] <= prep[2] and prep[3] <= min(dx[2], dw[2])
    return {
        "span": span,
        "dy": elapsed(dy, scatter),
        "z": z[3] - z[2],
        "adjoint": max(deriv[3], down[3]) - min(one("SmallHidden")[2], down[2]),
        "gate_prep": prep[3] - prep[2],
        "gate_to_products": min(dx[2], dw[2]) - prep[2],
        "products_end": max(dw[3], end[3]) - min(dx[2], dw[2]),
    }


def traces(d, idx, card, device):
    assert (
        same_sources(
            d["sources"],
            trial.sources(idx),
            "388012f9c8d7b0e70c7a7d77db98b953e363528248ad9fd560a164447adf1638",
            "e1fcd4b390f30a7a75023bba9762baf937048a93ef3727904be31c2b94b7980d",
        )
        and d["case"] == idx
        and d["device"] == device
    )
    assert set(d["arms"]) == {"current", trial.PLANS[idx]}
    for key in ("current", trial.PLANS[idx]):
        a = d["arms"][key]
        assert len(a["windows"]) == 26
        rows = [intervals(a, w, key) for w in a["windows"]]
        yield {
            "tokens": old.CASES[idx][1] * 8,
            "device": card,
            "schedule": key,
            "launches": len(a["windows"][0]),
            **{k + "_us": median(r[k] for r in rows) for k in rows[0]},
        }


def screens(root, card, device):
    initial = signature(ROOT / "initial_profile.py.txt")
    trace = old.load(root, f"focus{card}")
    assert trace["device"] == device and trace["driver"] in (
        initial,
        signature(Path(trial.screen.screen.study.__file__)),
    )
    assert (
        same_sources(
            trace["sources"],
            trial.trial.sources(5),
            "c637e7659fc2d8ee29ccea6463c4f29028b2e279461aca81bdfa2caef107c58b",
        )
        and trace["tail_sources"] == trial.prior.sources()
    )
    assert set(trace["arms"]) == {"mx", trial.prior.PLANS[5]}
    for key, a in trace["arms"].items():
        assert len(a["windows"]) == 26
        for w in a["windows"]:
            intervals(a, w, "mx" if key == "mx" else "current")
    for name, count, idx in (
        ("slabfull", 11, 0 if card else 5),
        ("pstores", 13, 5),
        ("restore3", 13, 0 if card else 5),
    ):
        d = old.load(root, f"{name}{card}")
        assert d["uuid"] == device and d["reverse"] == bool(card)
        assert d["case"] == idx and d["shape"] == list(old.CASES[idx])
        if name == "restore3":
            assert (
                same_sources(
                    d["sources"],
                    trial.screen.sources(idx),
                    "0c35be59ef5b6eb6195861421f5bf03d7aee2acd669edb10c8f1e3d3ad0d77ae",
                    "a01d3d73d09f1b75a6389e8ad52d7591ce9df4a9ba7021cae3ab0bc6d27254fb",
                )
                and trial.PLANS[idx] in d["ms"]
            )
        else:
            expected = trial.screen.screen.sources(idx)
            # The exploratory driver used dict(...) before the formatting fix.
            key = "profile_situ_e32_floor.py"
            assert d["sources"][key] in (initial, expected[key])
            assert same_sources(
                d["sources"],
                {**expected, key: d["sources"][key]},
                "bd25832338862c1a614c77b0a962d6fb1fdd4c02916c66373343fa62b8546372",
                "e372d32c22635ffa7e32856d7c5ed7882c8300a9ba89f675bb8a136a6fc9198c",
            )
        assert (
            len(d["ms"]) == count
            and d["checks"].keys() == d["ms"].keys() == d["setup"].keys()
        )
        for k, rows in d["ms"].items():
            assert len(rows) == 12 and len(d["checks"][k]) == 5 and d["setup"][k] > 0
            assert all(
                0.85 < c <= 1.0001 and 0 <= err < 0.6 for c, err in d["checks"][k]
            )
            assert all(len(r) == 4 and all(0 < v < math.inf for v in r) for r in rows)
            yield {
                "screen": name,
                "device": card,
                "tokens": d["shape"][1] * 8,
                "variant": k,
                **{
                    phase + "_us": 1000 * median(r[j] for r in rows)
                    for j, phase in enumerate(("forward", "backward", "adamw", "total"))
                },
            }


def dy(root, card, device):
    d = old.load(root, f"slab2{card}")
    assert d["device"] == device and d["driver"] == signature(Path(probe.__file__))
    assert d["kernel"] == signature(Path(probe.kernel.__file__))
    assert d["shape"] == list(old.CASES[0 if card else 5]) and d["checks"] == [
        0,
        1e-26,
        0.001,
        1,
        1e12,
    ]
    assert len(d["samples"]) == 4
    for mode, arms in d["samples"].items():
        assert len(arms) == 24
        for key, vals in arms.items():
            assert len(vals) == 24 and all(0 < v < math.inf for v in vals)
            yield {
                "device": card,
                "tokens": d["shape"][1] * 8,
                "condition": mode,
                "variant": key,
                "us": median(vals),
                "speedup": median(arms["current"]) / median(vals),
            }


def report(root):
    rows, windows, trials, micro = [], [], [], []
    devices = set()
    for card in (0, 1):
        device = old.load(root, f"fsmall{card}")["device"]
        devices.add(device)
        trials.extend(screens(root, card, device))
        micro.extend(dy(root, card, device))
        for idx, size in ((5, "small"), (0, "large")):
            for prefix in ("f", "m"):
                d = old.load(root, f"{prefix}{size}{card}")
                assert d["device"] == device and d["torch"] == "2.15.0+cu132"
                rows.extend(timing(d, idx, card, prefix == "m"))
            windows.extend(traces(old.load(root, f"t{size}{card}"), idx, card, device))
    assert len(devices) == 2
    for name, vals in (
        ("timing", rows),
        ("balanced", list(balanced(rows))),
        ("windows", windows),
        ("screens", trials),
        ("dy", micro),
    ):
        write(root / f"{name}.csv", vals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    report(p.parse_args().root)
