"""Check timing direction, duplicate measurements and stale trajectory rejection."""

from copy import deepcopy

import pytest

from benchmarks.report_situ_h128_banks import MODES, ROOT, SIZES, load, prep, step
from benchmarks.report_trained_moe_prefill import study


@pytest.mark.parametrize("e", [64, 128])
def test_bank_measurement_audit(e):
    ref = load(ROOT / f"hdxorder{e}.json")
    record = {k: ref[k] for k in ("bank", "device", "torch")}
    record.update(mode="screen", timings=[], speed={}, winner="codes")
    for n in SIZES:
        record["speed"][str(n)] = {}
        for name, speed in zip(MODES, (1.0, 2.0), strict=True):
            record["speed"][str(n)][name] = speed
            samples = []
            for i, order in enumerate(study.prof.ORDERS):
                for c in order:
                    other = (c == "B") ^ ref["reverse"]
                    samples.append(
                        {
                            "group": i,
                            "arm": name if other else "nv",
                            "us": 10 / speed if other else 10,
                        }
                    )
            record["timings"].append(
                {
                    "other": name,
                    "tokens": n,
                    "samples": samples,
                    "groups": [1 / speed] * 4,
                    "nv_speedup": 1 / speed,
                    "nv_us": study.prof.stats([10.0] * 16),
                    "other_us": study.prof.stats([10 / speed] * 16),
                }
            )
    rows = prep(record, ref)
    assert len(rows) == 8 and rows[-1]["speed"] == 2.0
    record["timings"][0] = record["timings"][-1]
    with pytest.raises(ValueError, match="Unexpected"):
        prep(record, ref)

    trial = deepcopy(ref)
    trial.update(control="original", mode="codes")
    for row in [*trial["groups"], trial["phase_ms"], trial["setup"]]:
        row["original"] = row.pop("mx")
    for row in [trial["history"], *(c["validation"] for c in trial["checks"])]:
        row.pop("mx")
        row["original"] = row["publish"]
    assert step(trial, ref, "codes")["speed"] == trial["gain"]
    trial["history"]["publish"][-1][0] += 0.001
    with pytest.raises(ValueError, match="trajectory"):
        step(trial, ref, "codes")


def test_h128_bank_precision_and_overlap():
    from benchmarks.report_situ_h128_banks import overlap, precision

    ref = load(ROOT / "hdxorder128.json")
    run = ROOT / "banks" / "run0"
    record = load(run / "precision.json")
    result = precision(record, ref, "codes")
    assert result["speed"] == result["mx_p50_ms"] / result["nv_p50_ms"]
    record["history"]["publish"][-1][0] += 0.05
    with pytest.raises(ValueError):
        precision(record, ref, "codes")
    pilot = load(run / "pilot.json")
    assert len(list(overlap(pilot, ref))) == 6
    pilot["publish"]["groups"][0][0][-1] += 0.1
    with pytest.raises(ValueError, match="event times"):
        list(overlap(pilot, ref))


def test_h128_gaps():
    from benchmarks.report_situ_h128_banks import intervals

    root = ROOT / "banks" / "run0" / "gaps"
    record = load(root / "precision.json")
    samples = load(root / "intervals.json")
    rows = list(intervals(record, samples))
    assert [r["gaps"] for r in rows] == [496, 496]
    assert [r["updates"] for r in rows] == [512, 512]
    samples[0]["gaps"][0] += 10
    with pytest.raises(ValueError, match="replay timing"):
        list(intervals(record, samples))
