"""Audit the paired E32 inline maxima study and rebuild its tables."""

import argparse
import math
from pathlib import Path
from statistics import median

from benchmarks.archive_sources import same_sources

from . import compare_situ_adjoint_peaks as trial
from . import report_situ_floor as prior
from .report_nvfp4_tail import write
from .report_situ_e32 import CASES, load

ROOT = trial.ROOT


def audit(d, idx):
    assert d["adjoint_plan"] == trial.PLAN and d["case"] == idx
    assert same_sources(
        d["adjoint_sources"],
        trial.sources(idx),
        "df7323dc8f625c18d5c80bf16a2d42e2d633ace8c5bc53b95a6678b6ac5c10be",
        "ea54d9e322810809c46ca97279064b98f901e815dbd0695ca2e908bafef3d830",
    )


def intervals(arm, w, direct):
    names = arm["names"]
    assert len(w) == (15 if direct else 17)
    assert all(0 <= k < len(names) and 0 <= s < e < math.inf for k, _, s, e in w)

    def match(part):
        return [e for e in w if part in names[e[0]]]

    def one(part):
        (event,) = match(part)
        return event

    hidden = one("ClearHidden" if direct else "SmallHidden")
    derivative = one("MaxDerivative" if direct else "CorrectedDerivative")
    prep = one("Restore")
    down, dx, dw = match("PingPongGemm")
    assert hidden[1] == derivative[1] == prep[1] != down[1] and dx[1] != dw[1]
    # Two incumbent same-stream boundaries intersect by a single 32 ns
    # timestamp increment. Keep recorded spans unchanged and verify launch order.
    assert hidden[2] < derivative[2] and hidden[3] <= derivative[2] + 0.032001
    assert max(derivative[3], down[3]) <= prep[2] and prep[3] <= min(dx[2], dw[2])
    if direct:
        assert not match("GradientPeaks")
    else:
        assert (
            derivative[3] <= one("scan_GradientPeaks")[2]
            and one("finish_GradientPeaks")[3] <= prep[2]
        )
    start = min(down[2], hidden[2])
    end = max(down[3], derivative[3])
    return {
        "span": max(e[3] for e in w) - min(e[2] for e in w),
        "hidden": hidden[3] - hidden[2],
        "down": down[3] - down[2],
        "derivative": derivative[3] - derivative[2],
        "combined": end - start,
        "wait_for_peaks": prep[2] - end,
        "through_peaks": prep[2] - start,
    }


def traces(d, idx, card, device):
    audit(d, idx)
    assert d["device"] == device and same_sources(
        d["sources"],
        trial.old.sources(idx),
        "388012f9c8d7b0e70c7a7d77db98b953e363528248ad9fd560a164447adf1638",
        "e1fcd4b390f30a7a75023bba9762baf937048a93ef3727904be31c2b94b7980d",
    )
    assert d["arms"].keys() == {"current", trial.PLAN}
    for name in ("current", trial.PLAN):
        a = d["arms"][name]
        assert len(a["windows"]) == 26
        rows = [intervals(a, w, name == trial.PLAN) for w in a["windows"]]
        yield {
            "tokens": CASES[idx][1] * 8,
            "device": card,
            "schedule": name,
            "launches": len(a["windows"][0]),
            **{k + "_us": median(r[k] for r in rows) for k in rows[0]},
        }


def screens(root, card, device):
    idx = 0 if card else 5
    for label, count in (("aderiv", 17), ("agemm", 18), ("amax2", 9)):
        d = load(root, f"{label}{card}")
        assert (
            d["case"] == idx and d["shape"] == list(CASES[idx]) and d["uuid"] == device
        )
        assert d["torch"] == "2.15.0+cu132" and d["reverse"] == bool(card)
        driver = trial.screen if label == "amax2" else trial.screen.prior
        assert same_sources(
            d["sources"],
            driver.sources(idx),
            "0af9367df4cf882425b340e68108c484c889c7b1a148615afdb625d725790b33",
            "15068c69cc1d9727b4a66397270cc264b01e3bfed07eb5bcdca68110279e644c",
            "281e53cbf2de86586774ba1d4b36d0dcffd0ae204b5a820387aac2367e5c8a35",
            "46ca5dc282d0ea133cbbd30cc940e166e012fad55e6c460274dfb694961dc382",
        )
        assert d["ms"].keys() == d["setup"].keys() == d["checks"].keys()
        assert len(d["ms"]) == count and "current" in d["ms"]
        if label == "amax2":
            assert trial.PLAN in d["ms"]
        for k, rows in d["ms"].items():
            assert len(rows) == 12 and d["setup"][k] > 0 and len(d["checks"][k]) == 5
            assert all(
                0.85 < c <= 1.0001 and 0 <= err < 0.6 for c, err in d["checks"][k]
            )
            assert all(len(r) == 4 and all(0 < v < math.inf for v in r) for r in rows)
            yield {
                "screen": label,
                "device": card,
                "tokens": CASES[idx][1] * 8,
                "schedule": k,
                **{
                    phase + "_us": median(r[j] for r in rows) * 1000
                    for j, phase in enumerate(("forward", "backward", "adamw", "total"))
                },
            }


def report(root):
    devices = set()
    rows, windows, studies = [], [], []
    for card in (0, 1):
        device = load(root, f"fsmall{card}")["device"]
        devices.add(device)
        studies.extend(screens(root, card, device))
        for idx, size in ((5, "small"), (0, "large")):
            for prefix in ("f", "m"):
                d = load(root, f"{prefix}{size}{card}")
                audit(d, idx)
                assert d["device"] == device and d["torch"] == "2.15.0+cu132"
                rows.extend(prior.timing(d, idx, card, prefix == "m"))
            windows.extend(traces(load(root, f"t{size}{card}"), idx, card, device))
    assert len(devices) == 2
    for name, vals in (
        ("timing", rows),
        ("balanced", list(prior.balanced(rows))),
        ("windows", windows),
        ("screens", studies),
    ):
        write(root / f"{name}.csv", vals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    report(p.parse_args().root)
